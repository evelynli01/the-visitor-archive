#!/usr/bin/env python3
"""Run a local retrieval baseline or explicitly evaluate the production agent."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import SimpleNamespace

DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parent
sys.path.insert(0, str(ROOT))

from museum_agent import DATA_FILE, JOURNEY_STAGES, MuseumAgent


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def redact(value):
    """Strip configured credentials and common token formats before persistence."""
    if isinstance(value, str):
        for key, secret in os.environ.items():
            if len(secret) >= 8 and re.search(r'(?:API[_-]?KEY|TOKEN|PASSWORD|SECRET)$', key, re.I):
                value = value.replace(secret, '[REDACTED CREDENTIAL]')
        return re.sub(r'AIza[A-Za-z0-9_-]{30,}|sk-[A-Za-z0-9_-]{16,}', '[REDACTED CREDENTIAL]', value)
    if isinstance(value, dict):
        return {redact(key): redact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    return value


class ObservedAgent(MuseumAgent):
    """Observe real retrieval and SDK request metadata without altering inputs."""

    def __init__(self):
        super().__init__()
        self.reset_observation()

    def reset_observation(self):
        self.retrieved = []
        self.supplied_ids = []
        self.requested_model = None
        self.reported_model = None
        self.http_status = None
        self.requests = 0

    def search_reviews(self, *args, **kwargs):
        reviews = super().search_reviews(*args, **kwargs)
        self.retrieved = [{'id': review['id'], 'museum': review['museum'], 'score': review['score']}
                          for review in reviews]
        return reviews

    def _get_client(self):
        client = super()._get_client()
        if client.max_retries != 0:
            raise RuntimeError('Evaluation requires SDK retries to be disabled')

        def create(**kwargs):
            self.requested_model = kwargs['model']
            evidence = json.loads(kwargs['messages'][-1]['content'])['reviews']
            self.supplied_ids = [str(review['id']) for review in evidence]
            self.requests += 1
            if self.requests > 1:
                raise RuntimeError('Evaluation allows one request per case')
            try:
                response = client.chat.completions.create(**kwargs)
            except Exception as exc:
                self.http_status = getattr(exc, 'status_code', None)
                raise
            self.reported_model = getattr(response, 'model', None)
            return response

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def select_cases(cases, specification):
    by_id = {case['id']: case for case in cases}
    if specification is None:
        return cases
    selected = set()
    for entry in specification.split(','):
        match = re.fullmatch(r'\s*(\d+)(?:\s*-\s*(\d+))?\s*', entry)
        if not match:
            raise ValueError('Use comma-separated IDs or inclusive ranges, such as 1,4,6-9.')
        first = int(match[1])
        last = int(match[2] or first)
        if first > last or first not in by_id or last not in by_id:
            raise ValueError(f'Invalid case ID or range: {entry.strip()}')
        selected.update(range(first, last + 1))
    return [case for case in cases if case['id'] in selected]


def verify_case(agent, case):
    options = agent.get_filter_options()
    allowed = {'region': options['regions'], 'museum_type': [*options['museum_types'], 'All Art Museums'],
               'museum_name': options['museums'], 'sentiment': options['sentiments']}
    for field, value in case['filters'].items():
        if field not in allowed or (value != 'all' and value not in allowed[field]):
            raise ValueError(f"Invalid {field} filter for case {case['id']}")
    size = len(agent.filter_reviews(case['filters']))
    expected = case.get('verified_scope')
    if size == 0 or (expected and size != expected['collection_size']):
        raise ValueError(f"Collection verification failed for case {case['id']}: {size} rows")
    if expected and len(agent.search_reviews(case['prompt'], limit=8, filters=case['filters'])) != expected[
        'retrieved_at_production_threshold'
    ]:
        raise ValueError(f"Retrieval verification failed for case {case['id']}")
    return size


def populated(item, fields):
    return all(isinstance(item.get(field), str) and item[field].strip() for field in fields)


def structural_checks(result, activity, supplied_ids):
    status = result.get('status')
    recommendations = result.get('recommendations')
    design = result.get('design')
    cited_ids = result.get('cited_ids')
    shape = (populated(result, ('summary',)) and isinstance(cited_ids, list)
             and all(isinstance(group, list) and all(isinstance(item, dict) for item in group)
                     for group in (recommendations, design)))
    if not shape:
        return {'output_structure_valid': False, 'citation_ids_valid': None}
    references = list(cited_ids)
    for item in recommendations + design:
        ids = item.get('evidence_ids')
        if not isinstance(ids, list):
            return {'output_structure_valid': False, 'citation_ids_valid': False}
        references.extend(ids)
    citations = (all(isinstance(ref, str) and ref in supplied_ids for ref in references)
                 if references else None)
    if status != 'success':
        if status == 'invalid_response':
            return {'output_structure_valid': False, 'citation_ids_valid': citations}
        if status not in {'no_matches', 'insufficient_evidence', 'rejected'}:
            return {'output_structure_valid': None, 'citation_ids_valid': citations}
        shape = not recommendations and not design and not cited_ids
    elif activity == 'imagine':
        shape = (bool(cited_ids) and not recommendations and len(design) in (2, 3)
                 and all(populated(item, ('name', 'description', 'visitor_experience', 'finding', 'testing'))
                         and isinstance(item.get('features'), list) and 2 <= len(item['features']) <= 4
                         and all(isinstance(text, str) and text.strip() for text in item['features'])
                         and item['evidence_ids'] for item in design))
        if shape:
            shape = len({item['name'].strip().casefold() for item in design}) == len(design)
    elif activity == 'journey':
        shape = (bool(cited_ids) and not recommendations
                 and tuple(item.get('stage') for item in design) == JOURNEY_STAGES
                 and any(item['evidence_ids'] for item in design)
                 and all(populated(item, ('visitor_need', 'friction', 'proposal', 'testing'))
                         and isinstance(item.get('finding'), str)
                         and bool(item['finding'].strip()) == bool(item['evidence_ids']) for item in design))
    else:
        shape = (bool(cited_ids) and not design and len(recommendations) <= 3
                 and all(populated(item, ('title', 'action')) and item['evidence_ids'] for item in recommendations))
    return {'output_structure_valid': bool(shape), 'citation_ids_valid': citations}


def evaluate(agent, case, mode, collection_size):
    agent.reset_observation()
    start = perf_counter()
    caught = None
    result = {}
    try:
        if mode == 'baseline':
            agent.search_reviews(case['prompt'], limit=8, filters=case['filters'])
            status = 'retrieved' if agent.retrieved else 'no_matches'
        else:
            result = agent.analyze(case['prompt'], filters=case['filters'], activity=case['activity'])
            status = result['status']
    except Exception as exc:
        status, caught = 'runner_error', type(exc).__name__
    latency = perf_counter() - start
    ids = [row['id'] for row in agent.retrieved]
    output = {field: result[field] for field in ('summary', 'recommendations', 'design') if field in result}
    if status == 'internal_error' or status == 'runner_error':
        category = 'application'
    elif status == 'unavailable' and (agent.http_status == 429 or result.get('exception_type') == 'RateLimitError'):
        category = 'rate_limit_or_quota'
    elif status == 'unavailable':
        category = 'service_failure'
    elif status == 'invalid_response':
        category = 'invalid_response'
    else:
        category = None
    if mode == 'baseline' and not caught:
        checks = {'output_structure_valid': len(ids) <= 8 and len(ids) == len(set(ids)),
                  'citation_ids_valid': None, 'expected_status': None, 'generation_success': None}
    else:
        checks = (structural_checks(result, case['activity'], set(agent.supplied_ids)) if result else
                  {'output_structure_valid': None, 'citation_ids_valid': None})
        checks.update(expected_status=None if category in {'service_failure', 'rate_limit_or_quota', 'application'}
                      or mode == 'baseline' else status in case['expected_statuses'],
                      generation_success=status == 'success' if mode == 'agent' else None)
    return {
        'response_status': status, 'retrieval_scope_count': collection_size,
        'retrieved_review_ids': ids, 'top_review_ids': ids[:8], 'retrieval_top8': agent.retrieved[:8],
        'model_input_review_ids': agent.supplied_ids, 'cited_evidence_ids': result.get('cited_ids', []),
        'generated_output': output if mode == 'agent' else None,
        'requested_model': agent.requested_model, 'provider_reported_model': agent.reported_model,
        'actual_model': agent.reported_model or agent.requested_model,
        'api_requests_attempted': agent.requests, 'http_status': agent.http_status,
        'exception_category': category, 'exception_type': caught or result.get('exception_type'),
        'latency_seconds': round(latency, 4), 'checks': checks,
    }


def fingerprint(mode, cases_path):
    files = (Path(__file__), cases_path, ROOT / 'museum_agent.py', DATA_FILE)
    return {
        'schema_version': 1, 'mode': mode,
        'configured_model': os.getenv('OPENAI_MODEL', 'gemini-3.6-flash') if mode == 'agent' else None,
        'sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        'python': sys.version.split()[0],
        'dependencies': {name: version(name) for name in ('numpy', 'pandas', 'scikit-learn', 'openai', 'python-dotenv')},
    }


def save(path, document):
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(redact(document), file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write('\n')
            file.flush()
            os.fsync(file.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=['baseline', 'agent'],
                        help='Only agent mode can make live API requests')
    parser.add_argument('--cases', help='Optional case IDs and inclusive ranges, e.g. 1,4,6-9')
    parser.add_argument('--output', type=Path, help='Run journal path, ending in .json')
    args = parser.parse_args()
    output = (args.output or DIRECTORY / 'results' / f'{args.mode}.json').resolve()
    if output.suffix != '.json':
        parser.error('--output must end in .json')
    cases_path = DIRECTORY / 'cases.json'
    cases = json.loads(cases_path.read_text(encoding='utf-8'))
    try:
        selected = select_cases(cases, args.cases)
    except ValueError as exc:
        parser.error(str(exc))
    agent = ObservedAgent()
    collection_sizes = {case['id']: verify_case(agent, case) for case in selected}
    manifest = fingerprint(args.mode, cases_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix('.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another evaluator is using this output journal.')
        if output.exists():
            document = json.loads(output.read_text(encoding='utf-8'))
            if document.get('manifest') != redact(manifest):
                parser.error('The journal uses a different source, configuration, or environment. Use a new --output path.')
        else:
            document = {'manifest': manifest, 'created_at': timestamp(), 'attempts': []}
        seen = {attempt['case_id']: attempt['state'] for attempt in document['attempts']}
        for case in selected:
            case_id = case['id']
            if case_id in seen:
                print(f"Case {case_id:02d}: skipped ({seen[case_id]})")
                continue
            attempt = {'case_id': case_id, 'activity': case['activity'], 'filters': case['filters'],
                       'prompt': case['prompt'], 'started_at': timestamp(), 'state': 'started'}
            document['attempts'].append(attempt)
            save(output, document)
            attempt.update(evaluate(agent, case, args.mode, collection_sizes[case_id]),
                           state='completed', finished_at=timestamp())
            save(output, document)
            print(f"Case {case_id:02d}: {attempt['response_status']}")
    print(f'Journal: {output}')


if __name__ == '__main__':
    main()
