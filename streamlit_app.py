import os
import re
from base64 import b64encode
from contextlib import nullcontext
from html import escape
from importlib import reload
from inspect import signature
from pathlib import Path
from threading import Lock

import pandas as pd
import plotly.express as px
import streamlit as st

import museum_agent


STATIC_DIR = Path(__file__).resolve().parent / 'static'
AGENT_SOURCE = STATIC_DIR.parent / 'museum_agent.py'
ACTIVITIES = {
    'understand': ('Explore visitor experiences',
                   'Ask a question to uncover visitor needs, frustrations, and highlights, with supporting reviews.',
                   'Your research question', 'Analyze visitor feedback'),
    'imagine': ('Create new experiences',
                'Describe an exhibition idea or challenge. Get two or three creative exhibition concepts informed by actual visitor feedback, with ideas for testing them.',
                'Exhibition idea or design challenge', 'Generate exhibition concepts'),
    'journey': ('Transform the visitor journey',
                'Describe a visit you want to improve. Get a proposed journey from arrival to departure, with potential friction points and design opportunities informed by actual visitor feedback.',
                'Visitor experience to explore', 'Propose a visitor journey'),
}
ACTIVITY_OUTPUTS = {'understand': 'reliable findings', 'imagine': 'evidence-informed concepts',
                    'journey': 'an evidence-informed visitor journey'}
CAN_SCROLL_TO_RESULTS = 'unsafe_allow_javascript' in signature(st.html).parameters
READY_MESSAGES = {'understand': 'Research results ready', 'imagine': 'Experience concepts ready',
                  'journey': 'Visitor journey ready'}
ALL_FILTERS = {'region': 'all', 'museum_type': 'all', 'museum_name': 'all'}
FILTER_STATE = {'region': 'filter_region', 'museum_type': 'filter_category'}
CLUSTER_LABELS = {
    0: 'General Place Impressions',
    1: 'Beauty & Aesthetics',
    2: 'General Museum Experiences',
    3: 'Positive Visitor Impressions',
    4: 'Art & Collections',
}
# Dataset country labels mapped to UN M49's ISO-alpha3 column.
# https://unstats.un.org/unsd/methodology/m49/
COUNTRY_CODES = {
    'Australia': 'AUS', 'Austria': 'AUT', 'China': 'CHN', 'France': 'FRA',
    'Germany': 'DEU', 'Greece': 'GRC', 'Israel': 'ISR', 'Italy': 'ITA',
    'Japan': 'JPN', 'Netherlands': 'NLD', 'Poland': 'POL', 'Russia': 'RUS',
    'Singapore': 'SGP', 'South Korea': 'KOR', 'Spain': 'ESP',
    'United Kingdom': 'GBR', 'United States': 'USA', 'Vatican City': 'VAT',
}
EXAMPLE_QUESTIONS = {
    'Overcrowding': 'What challenges do visitors describe with crowds and queues?',
    'Wayfinding': 'Where do visitors report difficulty finding their way through the museum?',
    'Accessibility': 'What accessibility barriers do visitors describe during their visits?',
    'Exhibition Design': 'Which exhibition features help visitors engage with the collections?',
    'Visitor Comfort': 'What do visitors say about seating, temperature, and places to rest?',
}
ACTIVITY_EXAMPLES = {
    'understand': EXAMPLE_QUESTIONS,
    'imagine': {
        'Curiosity and discovery': 'Imagine an interactive art exhibition that encourages curiosity and discovery.',
        'Families with young children': 'Design a welcoming museum experience for families with young children.',
        'Multisensory access': 'Imagine a multisensory exhibition that accommodates different accessibility needs.',
    },
    'journey': {
        'First-time visitors': 'Reimagine the visitor journey for a first-time museum visitor.',
        'A less overwhelming visit': 'Create a less overwhelming visitor journey through a crowded art museum.',
        'Different mobility needs': 'Reimagine a museum visit for visitors with different mobility needs.',
    },
}
PATTERN_QUESTIONS = {
    'All feedback': 'What do visitors praise or criticize about exhibitions, museum facilities, and staff?',
    'High ratings, negative sentiment': 'What concerns about crowds, tickets, staff, or accessibility appear in these five-star reviews?',
    'Low ratings, positive sentiment': 'What do visitors praise about exhibitions, collections, or staff in these one-star reviews?',
}
SENTIMENT_COLORS = {'Positive': '#718675', 'Neutral': '#D9C69D', 'Negative': '#9B5038'}
# Keep existing installations working where Streamlit predates the width keyword.
CHART_WIDTH = {'width': 'stretch'} if 'width' in signature(st.plotly_chart).parameters else {'use_container_width': True}
TABLE_WIDTH = {'width': 'stretch'} if 'width' in signature(st.dataframe).parameters else {'use_container_width': True}


@st.cache_resource
def load_agent(dataset_modified_ns, agent_modified_ns):
    imported_path = Path(museum_agent.__file__).resolve()
    if imported_path != AGENT_SOURCE:
        raise RuntimeError(f'Expected the local MuseumAgent at {AGENT_SOURCE}, but imported {imported_path}.')
    # A resource cache miss does not remove a previously imported Python module.
    if (getattr(museum_agent, 'SOURCE_MODIFIED_NS', None) != agent_modified_ns
            or 'activity' not in signature(museum_agent.MuseumAgent.analyze).parameters):
        reload(museum_agent)
    agent = museum_agent.MuseumAgent()
    signature(agent.analyze).bind('Research prompt', filters={}, activity='imagine', review_links=())
    return agent


def save_widget_value(key):
    st.session_state[key] = st.session_state[f'_{key}']


def remembered_widget(widget, label, key, default, **kwargs):
    # Streamlit removes widget keys when their widgets are absent on another page.
    st.session_state.setdefault(key, default)
    st.session_state[f'_{key}'] = st.session_state[key]
    return widget(label, key=f'_{key}', on_change=save_widget_value, args=(key,), **kwargs)


def render_sidebar():
    with st.sidebar, st.container(key='exhibition-sidebar'):
        if st.button('The Visitor Archive', key='archive-home'):
            st.switch_page(home_page)


def museum_names(value):
    if isinstance(value, str):
        return [value] if value and value != 'all' else []
    return list(value)


def set_collection(filters):
    for field, key in FILTER_STATE.items():
        st.session_state[key] = filters[field]
    st.session_state.research_museums = museum_names(filters['museum_name'])


def commit_collection(filters):
    st.session_state.applied_collection = filters.copy()
    st.session_state.studio_attempts = {}
    st.session_state.studio_generation = st.session_state.get('studio_generation', 0) + 1


def reset_studio():
    set_collection(ALL_FILTERS)
    commit_collection(ALL_FILTERS)
    for key in ('research_draft', 'imagine_draft', 'journey_draft'):
        st.session_state[key] = ''
    st.session_state.studio_prompts = {}
    st.session_state.pop('investigations', None)
    st.session_state.pop('latest_investigation', None)
    st.session_state.evidence_subset = None
    st.session_state.evidence_sentiment = 'all'
    st.session_state.evidence_limit = 10


def scope_label(filters, *, compact=False):
    selected = museum_names(filters['museum_name'])
    museum_label = ', '.join(selected) if selected else 'All matching museums'
    if compact and len(selected) > 3:
        museum_label = f"{', '.join(selected[:3])} and {len(selected) - 3} more"
    return ' · '.join([
        filters['region'] if filters['region'] != 'all' else 'All regions',
        filters['museum_type'] if filters['museum_type'] != 'all' else 'All categories',
        museum_label,
    ])


def collection_select(label, field, options, all_label):
    key = FILTER_STATE[field]
    previous = st.session_state.get(key, 'all')
    if previous not in options:
        st.session_state[key] = 'all'
        st.caption(f'{label} reset because {previous} is outside this selection.')
    return remembered_widget(st.selectbox, label, key, 'all', options=options,
                             format_func=lambda value: all_label if value == 'all' else value)


def render_scope(filters, scope, *, compact=False):
    st.write(f"**Current scope:** {scope_label(filters, compact=compact)}")
    st.caption(f'{scope.museum_name.nunique():,} museums · {len(scope):,} reviews')
    if scope.empty:
        st.warning('No reviews match this selection. Adjust the filters to see more of the collection.')


def render_filters():
    applied = st.session_state.get('applied_collection', ALL_FILTERS)
    with st.sidebar, st.container(key='exhibition-filters'):
        st.header('Research collection filters', anchor=False)
        st.caption('Apply your changes to update the collection. If this activity has a submitted brief, applying filters runs it again.')
        region = collection_select('Region', 'region', ['all', *sorted(df.region.unique())], 'All regions')
        regional = df if region == 'all' else df[df.region.eq(region)]
        types = sorted(regional.museum_type.unique())
        art = ['All Art Museums'] if {'Art & Fine Arts', 'Modern & Contemporary Art'}.intersection(types) else []
        category = collection_select('Museum category', 'museum_type', ['all', *art, *types], 'All categories')
        filters = {'region': region, 'museum_type': category}
        available = agent.filter_reviews(filters)
        names = sorted(available.museum_name.unique())
        selected = st.session_state.setdefault(
            'research_museums', museum_names(st.session_state.get('filter_museum', 'all')),
        )
        eligible = [name for name in selected if name in names]
        if eligible != selected:
            st.session_state.research_museums = eligible
            st.caption('Museum selections outside the current filters were removed.')
        selected = remembered_widget(st.multiselect, 'Museums', 'research_museums', [],
                                    options=names, placeholder='All matching museums · open to browse or search')
        st.caption('With no museums selected, the collection includes every museum matching the region and category.')
        # Preserve existing result keys for all-museum, single-museum, and multi-museum selections.
        selected = tuple(sorted(selected))
        filters['museum_name'] = selected if len(selected) > 1 else next(iter(selected), 'all')
        pending = filters != applied
        apply_column, reset_column = st.columns(2)
        apply = apply_column.button('Apply filters', key='apply-collection', type='primary', disabled=not pending or st.session_state.studio_request_lock.locked())
        reset_column.button('Reset filters', key='reset-collection', on_click=reset_studio)
        if apply:
            applied = filters
            commit_collection(applied)
        elif pending:
            st.caption('**Unapplied changes.** Results still use the Current scope. Click **Apply filters** to use these selections.')
    available = agent.filter_reviews({**applied, 'museum_name': 'all'})
    museums = museum_names(applied['museum_name'])
    scope = available[available.museum_name.isin(museums)] if museums else available
    return applied, scope, apply


def render_home():
    st.html('''<style>
        [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
        [data-testid="collapsedControl"] { display: none !important; }
    </style>''')
    with st.container(key='entrance'):
        left, right = st.columns([1.15, 1], gap='large', vertical_alignment='center')
        with left:
            st.html('''<header class="entrance-copy">
                <p class="archive-title">The Visitor Archive</p>
                <p class="exhibition-label">A museum experience design studio</p>
                <h1>Every museum tells a story. <em>So does every visitor.</em></h1>
                <p class="entrance-intro">Research what visitors notice, value, and struggle with. Use their feedback to imagine
                   exhibitions and design better museum visits.</p>
            </header>''')
            if st.button('Enter the Design Studio →', key='enter-studio', type='primary'):
                st.switch_page(studio_page)
        with right:
            artwork = b64encode((STATIC_DIR / 'exhibition-entrance.svg').read_bytes()).decode('ascii')
            st.html(f'<img class="entrance-art" src="data:image/svg+xml;base64,{artwork}" alt="">')

    st.html(f'''<dl class="entrance-statistics">
        <div><dt>Visitor voices</dt><dd>{len(df):,}</dd></div>
        <div><dt>Museums</dt><dd>{df.museum_name.replace('', pd.NA).nunique():,}</dd></div>
        <div><dt>Geographic regions</dt><dd>{df.region.replace('', pd.NA).nunique():,}</dd></div>
    </dl>''')
    render_collection_overview()


def average_rating(reviews):
    return pd.to_numeric(reviews.rating, errors='coerce').mean()


def metrics(reviews):
    with st.container(key='gallery-metrics'):
        a, b, c, d = st.columns(4)
        a.metric('Visitor voices', f'{len(reviews):,}')
        b.metric('Museums', reviews.museum_name.nunique())
        c.metric('Mean rating', f'{average_rating(reviews):.2f} / 5')
        d.metric('Negative reviews', int(reviews.sentiment.str.lower().eq('negative').sum()))


def chart(figure, **kwargs):
    figure.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#292D28', family='Arial, sans-serif', size=13),
        margin=dict(l=16, r=16, t=18, b=18),
    )
    figure.update_xaxes(gridcolor='#E3DAC9', zerolinecolor='#D6CEBD')
    st.plotly_chart(figure, **CHART_WIDTH, **kwargs)


def review_card(review, cited=False, *, show_museum=False, bordered=True):
    with st.container(border=True) if bordered else nullcontext():
        if show_museum:
            st.markdown(f"**{review['museum']}**")
        if cited:
            st.markdown("**Cited evidence**")
        st.caption(f"{review['sentiment']} · Rating {review['rating']}/5")
        st.write(review['text'])
        if review['review_link'].startswith('https://'):
            st.link_button('Original Google review', review['review_link'])


def render_map(scope):
    st.header('Geographic coverage', anchor=False)
    countries = scope.groupby('country').agg(
        reviews=('review_text', 'size'), museums=('museum_name', 'nunique'),
    ).reset_index()
    countries['iso3'] = countries.country.map(COUNTRY_CODES)
    world_map = px.choropleth(
        countries.dropna(subset=['iso3']), locations='iso3', locationmode='ISO-3',
        color='reviews', hover_name='country', hover_data={'museums': True, 'iso3': False},
        color_continuous_scale=['#D9C69D', '#9B5038'], projection='natural earth',
        labels={'reviews': 'Reviews', 'museums': 'Museums'},
    )
    world_map.update_geos(
        bgcolor='#F7F4ED', showland=True, landcolor='#EDE8DD',
        showcountries=True, countrycolor='#D5CCBA', showframe=False, showcoastlines=False,
        fitbounds=False, center=dict(lat=0, lon=0), projection_scale=1,
    )
    if st.button('Reset map view'):
        st.session_state.map_revision = st.session_state.get('map_revision', 0) + 1
    revision = st.session_state.get('map_revision', 0)
    world_map.update_layout(height=440, uirevision=f'archive-world-{revision}',
                            hoverlabel=dict(bgcolor='#F7F4ED', font_color='#292D28'))
    chart(world_map, key=f'collection-map-{revision}', config={'scrollZoom': False})
    st.caption('Shading represents the number of reviews in the current research collection by country. It does not show individual museum locations or total visitor volumes.')
    if st.checkbox('Show review counts by country', key='map-country-counts'):
        st.dataframe(countries[['country', 'reviews', 'museums']].rename(columns=str.title), **TABLE_WIDTH)


def review_counts(values, dimension):
    counts = values.value_counts().rename_axis(dimension).reset_index(name='Reviews')
    counts['Share'] = counts.Reviews / len(values)
    return counts


def render_patterns(scope):
    sentiment, themes = st.columns(2)
    with sentiment:
        st.subheader('Visitor sentiment', anchor=False)
        counts = review_counts(scope.sentiment, 'Sentiment')
        figure = px.pie(counts, names='Sentiment', values='Reviews', hole=.55,
                        color='Sentiment', color_discrete_map=SENTIMENT_COLORS)
        figure.update_traces(textinfo='label+percent',
                             hovertemplate='%{label}<br>%{value:,} reviews · %{percent:.1%}<extra></extra>')
        figure.update_layout(height=300)
        chart(figure)
        st.dataframe(counts, column_config={'Share': st.column_config.NumberColumn(format='percent')},
                     hide_index=True, **TABLE_WIDTH)
    with themes:
        st.subheader('Recurring themes · K-Means', anchor=False)
        counts = review_counts(scope.cluster.map(CLUSTER_LABELS).fillna('Unassigned'), 'Theme')
        figure = px.bar(counts, x='Reviews', y='Theme', orientation='h', custom_data=['Share'],
                        color_discrete_sequence=['#718675'])
        figure.update_traces(hovertemplate='%{y}<br>%{x:,} reviews · %{customdata[0]:.1%}<extra></extra>')
        figure.update_layout(height=300)
        chart(figure)
        st.dataframe(counts, column_config={'Share': st.column_config.NumberColumn(format='percent')},
                     hide_index=True, **TABLE_WIDTH)
        st.caption('TF-IDF weights words and phrases, and K-means groups similar review text into five exploratory themes. Each review gets one cluster, so themes can overlap in meaning and cannot establish how common a specific visitor experience is.')


def clear_comparison():
    st.session_state.compare_museums = []


def render_comparison(eligible):
    names = sorted(eligible.museum_name.unique())
    previous = st.session_state.get('compare_museums', [])
    removed = [name for name in previous if name not in names]
    if removed:
        st.session_state.compare_museums = [name for name in previous if name in names]
        st.info(f"Removed from comparison: {', '.join(removed)}.")
    chosen = remembered_widget(st.multiselect, 'Choose two to four museums', 'compare_museums', [],
                               options=names, max_selections=4, disabled=not names,
                               placeholder='Open to browse or type to search')
    st.button('Clear comparison selection', on_click=clear_comparison, disabled=not chosen)
    if len(names) < 2:
        st.info('The archive needs at least two museums for a comparison.')
        return
    if len(chosen) < 2:
        st.caption('Select at least two museums to display a comparison.')
        return
    reviews = eligible[eligible.museum_name.isin(chosen)]
    counts = pd.crosstab(reviews.museum_name, reviews.sentiment, normalize='index')
    shares = counts.reset_index().melt('museum_name', var_name='Sentiment', value_name='Share')
    figure = px.bar(shares, x='Share', y='museum_name', color='Sentiment', orientation='h',
                    color_discrete_map=SENTIMENT_COLORS, labels={'museum_name': 'Museum'})
    figure.update_xaxes(tickformat='.0%', range=[0, 1])
    figure.update_traces(hovertemplate='%{y}<br>%{x:.1%}<extra>%{fullData.name}</extra>')
    chart(figure)
    totals = (reviews.assign(numeric_rating=pd.to_numeric(reviews.rating, errors='coerce'))
              .groupby('museum_name').agg(Reviews=('review_text', 'size'),
                                         **{'Average rating': ('numeric_rating', 'mean')}))
    totals.index.name = 'Museum'
    formats = {'Average rating': st.column_config.NumberColumn(format='%.2f')}
    formats.update({sentiment: st.column_config.NumberColumn(format='percent') for sentiment in counts})
    st.dataframe(totals.join(counts), column_config=formats, **TABLE_WIDTH)


def render_evidence(result, *, display_key=None):
    st.header('Supporting visitor reviews', anchor=False)
    st.caption('These display filters change the reviews shown here immediately. The research collection stays the same.')
    pool = result['reviews']
    cited = set(result['cited_ids'])
    cited.update(str(review_id) for item in result['recommendations'] for review_id in item['evidence_ids'])
    sentiments = ['all', *sorted({review['sentiment'] for review in pool})]
    sentiment_key = f'{display_key}_evidence_sentiment' if display_key else 'evidence_sentiment'
    limit_key = f'{display_key}_evidence_limit' if display_key else 'evidence_limit'
    if st.session_state.get(sentiment_key) not in sentiments:
        st.session_state[sentiment_key] = 'all'
    sentiment = remembered_widget(st.selectbox, 'Refine evidence by sentiment', sentiment_key, 'all',
                                  options=sentiments, format_func=lambda value: 'All sentiments' if value == 'all' else value)
    matches = [review for review in pool if sentiment == 'all' or review['sentiment'] == sentiment]
    matches.sort(key=lambda review: review['id'] not in cited)
    limit = remembered_widget(st.slider, 'Reviews to display', limit_key, 10, min_value=5, max_value=50)
    shown = matches[:limit]
    if not shown:
        st.info('There are no matching reviews to display.')
        return
    st.caption(f'{len(shown):,} of {len(matches):,} matching reviews shown · Cited reviews appear first')
    matching_by_museum = {}
    for review in matches:
        matching_by_museum.setdefault(review['museum'], []).append(review)
    shown_by_museum = {}
    for review in shown:
        shown_by_museum.setdefault(review['museum'], []).append(review)
    for museum, reviews in shown_by_museum.items():
        matching = matching_by_museum[museum]
        cited_count = sum(review['id'] in cited for review in matching)
        with st.expander(f'{museum} · {len(matching):,} matching · {cited_count:,} cited'):
            for review in reviews:
                review_card(review, cited=review['id'] in cited)


def supporting_reviews(review_lookup, evidence_ids):
    return [review_lookup[review_id] for review_id in dict.fromkeys(map(str, evidence_ids))
            if review_id in review_lookup]


def render_supporting_reviews(review_lookup, evidence_ids, *, expandable=True, bordered=True):
    reviews = supporting_reviews(review_lookup, evidence_ids)
    label = f'View supporting reviews · {len(reviews)}' if reviews else 'View supporting reviews'
    with st.expander(label) if expandable else nullcontext():
        if not expandable:
            st.markdown('**Supporting visitor reviews**')
        if not reviews:
            st.caption('There are no directly cited reviews for this proposal.')
        for index, review in enumerate(reviews):
            if index and not bordered:
                st.divider()
            review_card(review, show_museum=True, bordered=bordered)


def clean_hypothesis(text):
    return re.sub(r'^\s*(?:(?:design\s+)?hypothesis\s*:\s*)+', '', text, flags=re.IGNORECASE).strip()


def render_opportunities(result, review_lookup):
    st.header('Design opportunities', anchor=False)
    recommendations = result['recommendations']
    if not recommendations:
        st.info('This analysis produced no design hypotheses with validated evidence references.')
        return
    st.caption('Validate these design hypotheses with visitors and staff before implementation.')
    for index, item in enumerate(recommendations):
        main, details = illustrated_result_card(f'concept-card-discover-{index}', index)
        with main:
            st.caption(f'Design hypothesis {index + 1:02d}')
            st.subheader(clean_hypothesis(item['title']), anchor=False)
            st.write(clean_hypothesis(item['action']))
        with details:
            render_supporting_reviews(review_lookup, item['evidence_ids'], bordered=False)


def initialize_studio_state():
    st.session_state.setdefault('studio_request_lock', Lock())
    if 'studio_prompts' not in st.session_state:
        previous = [*st.session_state.get('investigations', {}).values(),
                    *st.session_state.get('studio_attempts', {}).values()]
        st.session_state.studio_prompts = {item.get('activity', 'understand'): item['question'] for item in previous}


def run_analysis(question, filters, subset=None, *, activity='understand', trigger='submit'):
    lock = st.session_state.studio_request_lock
    if not lock.acquire(blocking=False):
        print(f'Studio generation activity={activity} trigger={trigger} status=already_running exception=none')
        return None
    try:
        revision = st.session_state.get('studio_generation', 0)
        st.session_state.studio_prompts[activity] = question
        st.session_state.setdefault('studio_attempts', {}).pop(activity, None)
        arguments = {} if subset is None else {'review_links': subset['review_links']}
        if activity != 'understand':
            arguments['activity'] = activity
        try:
            result = agent.analyze(question, filters=filters, **arguments)
        except Exception as exc:
            result = {'status': 'internal_error', 'exception_type': type(exc).__name__, 'reviews': []}
        print(f"Studio generation activity={activity} trigger={trigger} status={result['status']} "
              f"exception={result.get('exception_type') or 'none'}")
        if revision != st.session_state.get('studio_generation', 0):
            return None
        saved = {'question': question, 'filters': filters.copy(), 'subset': subset,
                 'result': result, 'activity': activity}
        st.session_state.studio_attempts[activity] = saved
        return saved
    finally:
        lock.release()


def use_example_question(question, draft_key='research_draft'):
    st.session_state[draft_key] = question


def clear_evidence_subset():
    st.session_state.evidence_subset = None


def concept_illustration(index):
    motifs = (
        '<path d="M23 61h34v10H23z" fill="#d9c69d"/><path d="M31 61h20V49l-4-5v-8c5-4 7-11 4-17-4-8-15-9-21-3-3 3-4 6-4 11l-4 6h6v6c0 3 4 5 8 5v7z" fill="#bb826c"/>',
        '<path d="M12 15h56v50H12z" fill="#d9c69d"/><path d="M17 20h46v40H17z" fill="#f7f4ed"/><path d="m21 55 13-16 8 8 8-11 9 19z" fill="#718675"/><circle cx="51" cy="30" r="5" fill="#bb826c"/>',
        '<path d="M22 57h36v15H22z" fill="#d9c69d"/><path d="M27 57c-9-14-2-30 13-30s22 16 13 30z" fill="#718675"/><path d="M40 27V13m-6 5h12" fill="none"/>',
    )
    motif = motifs[index % len(motifs)]
    artwork = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 80">
        <rect x="1" y="1" width="78" height="78" rx="2" fill="#ebe5d7" stroke="#c6bba8"/>
        <g stroke="#794431" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round">{motif}</g>
    </svg>'''
    return b64encode(artwork.encode('utf-8')).decode('ascii')


JOURNEY_ICONS = (
    '<path d="M5 19V10a7 7 0 0 1 14 0v9M9 19V10a3 3 0 0 1 6 0v9M3 19h18M2 22h20"/>',
    '<path d="M12 3v18m-4 0h8M4 5h14l3 3-3 3H4zm16 8H7l-3 3 3 3h13"/>',
    '<rect x="3" y="4" width="18" height="16" rx="1"/><path d="M6 7h12v10H6zm0 9 4-4 3 2 3-4 2 3"/><circle cx="10" cy="9.5" r=".7"/>',
    '<path d="M5 5v9h14V8H5m-2 6h18v3H3zm3 3v3m12-3v3M8 11h8"/>',
    '<path d="M10 4H4v16h6m-3-4v4m5-8h9m-4-4 4 4-4 4M2 22h12"/>',
)


def illustrated_result_card(key, index):
    artwork = concept_illustration(index)
    st.html(f'<style>.st-key-{key} {{ --concept-art: url("data:image/svg+xml;base64,{artwork}"); }}</style>')
    with st.container(key=key, border=True):
        main = st.container(key=f'result-card-main-{key}')
        details = st.container(key=f'result-card-details-{key}')
    return main, details


def render_concept_cards(design, review_lookup):
    with st.container(key='concept-stack'):
        for index, item in enumerate(design):
            main, details = illustrated_result_card(f'concept-card-{index}', index)
            with main:
                st.subheader(item['name'], anchor=False)
                st.write(item['description'])
                st.markdown('**Key design features**')
                for feature in item['features']:
                    st.write(f'• {feature}')
            with details:
                with st.expander('Explore concept'):
                    st.markdown(f"**Intended experience**  \n{item['visitor_experience']}")
                    render_design_basis(item)
                    render_supporting_reviews(review_lookup, item['evidence_ids'], expandable=False, bordered=False)


def select_journey_stage(index):
    st.session_state.journey_stage = index


def render_journey(design, review_lookup):
    active = st.session_state.get('journey_stage', 0)
    with st.container(key='journey-stages'):
        columns = st.columns(len(design), gap='small')
        for index, (column, item) in enumerate(zip(columns, design)):
            key = f'stage-select-{index}'
            icon = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
                    'stroke="#455840" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
                    f'{JOURNEY_ICONS[index]}</svg>')
            artwork = b64encode(icon.encode('utf-8')).decode('ascii')
            st.html(f'<style>.st-key-{key} button {{ --stage-art: url("data:image/svg+xml;base64,{artwork}"); }}</style>')
            with column:
                st.button(f"{index + 1:02d} · {item['stage']}", key=key,
                          type='primary' if active == index else 'secondary',
                          on_click=select_journey_stage, args=(index,))

    item = design[active]
    with st.container(key='journey-detail', border=True):
        st.subheader(item['stage'], anchor=False)
        needs, response = st.columns([1, 1.2], gap='medium')
        with needs:
            st.markdown(f"**Potential visitor need**  \n{item['visitor_need']}")
        with response:
            st.markdown(f"**Proposed design response**  \n{item['proposal']}")
        with st.expander('Research and testing details'):
            st.markdown(f"**Possible friction**  \n{item['friction']}")
            render_design_basis(item)
        render_supporting_reviews(review_lookup, item['evidence_ids'])


def render_design_output(design, activity, review_lookup):
    st.caption('These are design hypotheses to test with visitors and staff. The illustrations are conceptual.')
    if activity == 'imagine':
        render_concept_cards(design, review_lookup)
    else:
        render_journey(design, review_lookup)


def render_design_basis(item):
    if item['evidence_ids']:
        st.markdown(f"**What visitors reported**  \n{item['finding']}")
    else:
        st.caption('No direct review evidence for this stage. Treat it as a hypothesis.')
    st.markdown(f"**What to test**  \n{item['testing']}")


def render_submission_status(slot, attempt, activity):
    if not attempt:
        return
    status = attempt['result']['status']
    if status == 'success':
        tone, message = 'ready', READY_MESSAGES[activity]
    else:
        messages = {'insufficient_evidence': 'Insufficient evidence', 'no_matches': 'No matching reviews',
                    'unavailable': 'AI service unavailable', 'invalid_response': 'Invalid AI response',
                    'rejected': 'Request not supported', 'internal_error': 'Studio error'}
        tone, message = 'issue', messages.get(status, 'No result available')
    checkmark = '<span aria-hidden="true">✓</span> ' if tone == 'ready' else ''
    slot.html(f'<p class="studio-status studio-status-{tone}" role="status">{checkmark}{message}</p>')


def evidence_guidance(filters, subset):
    if subset:
        return 'Try clearing the evidence restriction or asking a more general question.'
    if museum_names(filters['museum_name']):
        return ('Select additional museums in the sidebar, choose a different museum, or ask a more general question. '
                'The museum selector supports multiple selections.')
    if filters['region'] != 'all':
        return 'Choose All regions or a different region, or revise your question.'
    if filters['museum_type'] != 'all':
        return 'Choose All categories or a related category, or revise your question.'
    return 'Try a more general question or choose one of the example prompts above.'


def show_outcome(attempt, activity):
    result = attempt['result']
    status = result['status']
    output = ACTIVITY_OUTPUTS[activity]
    if status in {'no_matches', 'insufficient_evidence'}:
        museums = museum_names(attempt['filters']['museum_name'])
        if status == 'no_matches':
            message = 'No visitor reviews matched this prompt in the applied selection.'
        elif museums:
            message = f'The selected museums do not have enough relevant visitor feedback for {output}.'
        else:
            message = f'The available reviews do not contain enough information about this topic for {output}.'
        st.info(f"{message} {evidence_guidance(attempt['filters'], attempt['subset'])}")
        if not museums:
            first, second = list(ACTIVITY_EXAMPLES[activity])[:2]
            st.caption(f'Try **{first}** or **{second}** from the example prompts.')
    elif status in {'unavailable', 'invalid_response'}:
        cause = ('The AI service is temporarily unavailable.' if status == 'unavailable'
                 else 'The AI response could not be validated.')
        evidence_note = ' You can still explore the matching visitor reviews below.' if result['reviews'] else ''
        st.warning(f'{cause} Try submitting again to generate {output}.{evidence_note}')
    elif status == 'internal_error':
        st.error('The Studio encountered an error while preparing this result. Try submitting again.')
    elif status == 'rejected':
        st.info(f'This request cannot be used to generate {output}. Try a prompt about museum visitor experiences.')


def render_research(filters, scope, activity, apply_filters=False):
    with st.container(key='research-content'):
        subset = st.session_state.get('evidence_subset')
        evidence = scope if subset is None else scope[scope.review_link.isin(subset['review_links'])]
        if subset is not None:
            st.info(f"Evidence subset · {subset['label']} · {len(evidence):,} reviews in the current collection")
            st.button('Clear evidence restriction', on_click=clear_evidence_subset)

        title, description, label, action = ACTIVITIES[activity]
        with st.container(key='activity-intro'):
            st.header(title, anchor=False)
            st.write(description)
        examples = ACTIVITY_EXAMPLES[activity]
        draft_key = 'research_draft' if activity == 'understand' else f'{activity}_draft'
        placeholder = next(iter(examples.values()))
        draft = remembered_widget(st.text_area, label, draft_key, '', placeholder=placeholder, max_chars=500)
        action_column, status_column = st.columns([1, 3], vertical_alignment='center', gap='small')
        run = action_column.button(action, key='analyze-research', type='primary',
                                   disabled=evidence.empty or st.session_state.studio_request_lock.locked())
        status_slot = status_column.empty()
        st.caption('Example questions' if activity == 'understand' else 'Example prompts')
        with st.container(key='question-pills'):
            for topic, question in examples.items():
                st.button(topic, key=f'example-{topic}', type='primary' if draft == question else 'secondary',
                          on_click=use_example_question, args=(question, draft_key))

        results_slot = st.empty()
        prompt = st.session_state.studio_prompts.get(activity) if apply_filters else (draft.strip() if run else '')
        if prompt:
            results_slot.empty()
            trigger = 'apply_filters' if apply_filters else 'submit'
            with status_slot.container(), st.spinner('Retrieving visitor reviews and preparing results…'):
                attempt = run_analysis(prompt, filters, subset, activity=activity, trigger=trigger)
            if activity == 'journey' and attempt and attempt['result']['status'] == 'success':
                select_journey_stage(0)
        else:
            attempt = st.session_state.get('studio_attempts', {}).get(activity)
            if run:
                st.warning('Enter a question or design brief to continue.')
        if not attempt or attempt['filters'] != filters or attempt.get('subset') != subset:
            return
        render_submission_status(status_slot, attempt, activity)
        with results_slot.container():
            render_attempt(attempt, activity)
            if apply_filters and prompt:
                if CAN_SCROLL_TO_RESULTS:
                    st.html("""<script>
                        requestAnimationFrame(() => document.getElementById('studio-results')?.scrollIntoView({block: 'start'}));
                    </script>""", unsafe_allow_javascript=True)
                else:
                    status_column.markdown('[Jump to results](#studio-results)')


def render_attempt(attempt, activity):
    headings = {'understand': 'Research findings', 'imagine': 'Experience concepts',
                'journey': 'Proposed visitor journey'}
    result = attempt['result']
    heading = 'Visitor insights' if activity != 'understand' and result['status'] == 'success' else headings[activity]
    st.html(f'<h2 id="studio-results">{heading}</h2>')
    if activity == 'understand':
        st.caption(f"Submitted brief · {attempt['question']}")
        st.caption(f"Analyzed collection · {scope_label(attempt['filters'])}")
        if attempt.get('subset') is not None:
            st.caption(f"Evidence subset · {attempt['subset']['label']}")
    if result['status'] != 'success':
        show_outcome(attempt, activity)
        if result['reviews']:
            render_evidence(result)
        return
    review_lookup = {str(review['id']): review for review in result['reviews']}
    evidence_count = f"{result['retrieved_count']:,} reviews supplied for analysis · {result['filtered_count']:,} eligible reviews"
    if activity == 'understand':
        with st.container(key='insight-summary', border=True):
            st.html('<h3>What visitors shared</h3>')
            st.write(result['summary'])
            st.caption(evidence_count)
        render_opportunities(result, review_lookup)
    else:
        st.write(result['summary'])
        if result.get('design'):
            st.header(headings[activity], anchor=False)
            render_design_output(result['design'], activity, review_lookup)
    render_evidence(result)
    with st.expander('Research limitations and workflow'):
        st.write('The archive contains historical reviews. The analysis draws on a relevance-ranked sample, and the findings may not reflect all visitors or current museum conditions.')
        st.write(result['workflow'])


def render_rating_sentiment(scope):
    st.header('Ratings and written sentiment', anchor=False)
    st.write('A high rating can accompany negative language, and a low rating can accompany positive language.')
    st.caption('Mismatches can reflect mixed experiences, sarcasm, translation issues, or sentiment classification errors. '
               'They do not establish whether a visitor was satisfied or dissatisfied.')
    scores = pd.to_numeric(scope.sentiment_score, errors='coerce')
    scored = scope.loc[scores.between(-1, 1)].assign(sentiment_score=scores)
    high_negative = scored[scored.rating.eq(5) & scored.sentiment.eq('Negative')]
    low_positive = scored[scored.rating.eq(1) & scored.sentiment.eq('Positive')]
    groups = dict(zip(PATTERN_QUESTIONS, (scored, high_negative, low_positive)))
    choices = list(groups)
    left, right = st.columns(2)
    left.metric('Five-star reviews with negative sentiment', f'{len(high_negative):,}')
    right.metric('One-star reviews with positive sentiment', f'{len(low_positive):,}')
    pattern = remembered_widget(st.radio, 'Feedback pattern', 'rating_pattern', choices[0],
                                options=choices, horizontal=True)
    matching = groups[pattern]
    st.caption(f'{len(matching):,} matching reviews · {len(scored):,} scored reviews in the current collection')
    if matching.empty:
        st.info('No reviews match this pattern. Choose another pattern or adjust the collection filters.')
        return

    figure = px.scatter(
        matching, x='sentiment_score', y='rating', color='sentiment', symbol='sentiment', opacity=.52,
        color_discrete_map=SENTIMENT_COLORS, hover_name='museum_name',
        hover_data={'sentiment_score': ':.3f', 'rating': True, 'sentiment': True},
        labels={'sentiment_score': 'Sentiment score (negative to positive)', 'rating': 'Visitor rating (stars)',
                'sentiment': 'Text sentiment'},
    )
    figure.update_xaxes(range=[-1.05, 1.05], tickvals=[-1, -.5, 0, .5, 1])
    figure.update_yaxes(range=[.7, 5.3], tickvals=[1, 2, 3, 4, 5])
    figure.update_traces(marker_size=8, marker_line_width=.5, marker_line_color='#57594F')
    figure.update_layout(height=400, legend=dict(orientation='h', y=1.04, x=0))
    chart(figure)

    if st.button('Investigate this pattern →', key='investigate-rating-pattern', type='primary'):
        set_collection(ALL_FILTERS)
        commit_collection(ALL_FILTERS)
        st.session_state.evidence_subset = {'label': pattern, 'review_links': tuple(matching.review_link)}
        use_example_question(PATTERN_QUESTIONS[pattern])
        st.session_state.studio_activity = 'understand'
        st.switch_page(studio_page)

    st.subheader('Reviews behind this pattern', anchor=False)
    page_size = 5
    page_count = (len(matching) + page_size - 1) // page_size
    page_key = (pattern, tuple(matching.review_link))
    if st.session_state.get('pattern_page_scope') != page_key:
        st.session_state.pattern_page_scope = page_key
        st.session_state.pattern_page = 1
    page = remembered_widget(st.number_input, 'Review page', 'pattern_page', 1, min_value=1, max_value=page_count,
                             disabled=page_count == 1)
    show_original = st.checkbox('Show original text alongside translations', key='pattern-original-text')
    for review in matching.iloc[(page - 1) * page_size:page * page_size].itertuples(index=False):
        with st.container(border=True):
            st.subheader(review.museum_name, anchor=False)
            st.caption(f'{review.rating}/5 stars · {review.sentiment} text sentiment · Score {review.sentiment_score:+.3f}')
            if show_original and review.was_translated == 1 and review.original_review_text.strip():
                original, translated = st.columns(2)
                original.markdown('**Original text**')
                original.text(review.original_review_text)
                translated.markdown('**Translation**')
                translated.text(review.review_text)
            else:
                st.text(review.review_text)
            st.link_button('Original Google review', review.review_link)


def select_activity(activity):
    st.session_state.studio_activity = activity


def render_activity_navigation():
    choices = (
        ('understand', 'Discover', 'Explore visitor experiences', 'studio-understand.svg'),
        ('imagine', 'Create', 'Create new experiences', 'studio-imagine.svg'),
        ('journey', 'Transform', 'Transform the visitor journey', 'studio-reimagine.svg'),
    )
    active = st.session_state.setdefault('studio_activity', 'understand')
    with st.container(key='studio-activities'):
        columns = st.columns(3, gap='small')
        for column, (activity, title, description, artwork) in zip(columns, choices):
            key = f'activity-{activity}'
            art = b64encode((STATIC_DIR / artwork).read_bytes()).decode('ascii')
            st.html(f'<style>.st-key-{key} button {{ --activity-art: url("data:image/svg+xml;base64,{art}"); }}</style>')
            with column:
                st.button(f'**{title}**  \n{description}', key=key,
                          type='primary' if active == activity else 'secondary',
                          on_click=select_activity, args=(activity,))
    return active


def render_studio():
    initialize_studio_state()
    render_sidebar()
    title, artwork = st.columns([5, 1], vertical_alignment='center')
    with title:
        st.html('''<header class="gallery-header">
            <h1>Design Studio</h1>
            <p class="gallery-intro">Research visitor experiences, develop exhibition concepts, and design the journey through a museum.</p>
        </header>''')
    with artwork:
        illustration = b64encode((STATIC_DIR / 'research-arch.svg').read_bytes()).decode('ascii')
        st.html(f'<img class="research-arch" src="data:image/svg+xml;base64,{illustration}" alt="">')

    filters, scope, apply = render_filters()
    activity = render_activity_navigation()
    render_scope(filters, scope, compact=True)
    render_research(filters, scope, activity, apply_filters=apply)



def render_collection_overview():
    with st.container(key='archive-overview'):
        st.header('Explore the Collection', anchor=False)
        st.caption(f'Complete archive · {len(df):,} reviews · {df.museum_name.nunique():,} museums')
        with st.expander('Geography and collection statistics', expanded=True):
            metrics(df)
            render_map(df)
        with st.expander('Museum categories'):
            categories = (df.groupby('museum_type').agg(Museums=('museum_name', 'nunique'),
                                                        Reviews=('review_text', 'size')).reset_index())
            categories = categories.rename(columns={'museum_type': 'Museum category'}).sort_values('Museums')
            figure = px.bar(categories, x='Museums', y='Museum category', orientation='h',
                            hover_data=['Reviews'], color_discrete_sequence=['#718675'])
            chart(figure)
            st.dataframe(categories, hide_index=True, **TABLE_WIDTH)
        with st.expander('Supporting research tools'):
            tool = remembered_widget(st.selectbox, 'Choose a research tool', 'studio_tool', None,
                                     options=['Museum comparison', 'Sentiment and K-Means themes',
                                              'Ratings and written sentiment'],
                                     placeholder='Select a research tool')
            if tool == 'Museum comparison':
                render_comparison(df)
            elif tool == 'Sentiment and K-Means themes':
                render_patterns(df)
            elif tool == 'Ratings and written sentiment':
                render_rating_sentiment(df)


st.set_page_config(page_title='The Visitor Archive', layout='wide', initial_sidebar_state='expanded')
for key in ('OPENAI_API_KEY', 'OPENAI_BASE_URL', 'OPENAI_MODEL'):
    try:
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key])
    except Exception:
        pass

home_page = st.Page(render_home, title='The Visitor Archive', default=True)
studio_page = st.Page(render_studio, title='Design Studio', url_path='studio')
current_page = st.navigation([home_page, studio_page], position='hidden')
st.html(STATIC_DIR / 'exhibition.css')
agent = load_agent(museum_agent.DATA_FILE.stat().st_mtime_ns, AGENT_SOURCE.stat().st_mtime_ns)
df = agent.df
current_page.run()
st.html('<footer class="archive-footer">The Visitor Archive · Exploratory research based on a limited historical review dataset.</footer>')
