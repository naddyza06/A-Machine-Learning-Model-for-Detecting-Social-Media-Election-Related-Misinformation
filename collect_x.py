"""Collect public X (Twitter) posts for screening, with a hard spending cap.

Uses the X API v2 full-archive search (GET /2/tweets/search/all), which is
available on X's pay-per-use plan. X bills per post returned (USD 0.005 per
post read at the time of writing; check console.x.com before each batch).
The script never fetches more than --max-posts in one run, and prints the
worst-case cost before it starts.

Output rows follow data/raw_records.csv plus screening-aid columns. Author
usernames, author IDs and profile data are NOT stored (POPIA data
minimisation). Retweets are excluded automatically (-is:retweet).

Usage (VS Code terminal; the token is read from X_BEARER_TOKEN in the .env file):
  .\\.venv\\Scripts\\python.exe collect_x.py --queries data/x_queries.txt `
      --start 2024-02-01 --end 2024-06-30 --max-posts 2000 `
      --output data/raw/x_batch01.csv --log data/raw/x_log_batch01.csv --collector NM
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from collect_youtube import LOG_FIELDS, load_env_file, now_iso, read_list, write_csv, zu_hint

URL = 'https://api.x.com/2/tweets/search/all'
PRICE_PER_POST_USD = 0.005  # update from console.x.com if X changes pricing
RAW_FIELDS = ['record_id', 'source_id', 'session_id', 'original_post_url', 'posted_at', 'collected_at',
              'original_text', 'context_notes', 'translation_notes', 'language', 'claim_group_id', 'collector_id',
              'record_type', 'parent_record_id', 'zu_hint_score', 'also_found_in_sessions', 'platform_lang_tag']


def stable_id(native_id):
    return 'XP' + hashlib.sha256(native_id.encode()).hexdigest()[:12].upper()


class XClient:
    def __init__(self, token, pause=1.05, opener=urllib.request.urlopen, sleeper=time.sleep):
        self.token, self.pause, self.opener, self.sleep = token, pause, opener, sleeper
        self.requests = 0

    def search(self, **params):
        req = urllib.request.Request(URL + '?' + urllib.parse.urlencode({k: v for k, v in params.items() if v}),
                                     headers={'Authorization': f'Bearer {self.token}', 'User-Agent': 'isizulu-research-collector'})
        for attempt in range(5):
            try:
                with self.opener(req, timeout=60) as r:
                    self.requests += 1
                    self.sleep(self.pause)  # full-archive search allows about 1 request per second
                    return json.loads(r.read().decode('utf-8'))
            except urllib.error.HTTPError as e:
                body = e.read().decode('utf-8', 'replace')[:300]
                if e.code == 429 and attempt < 4:
                    reset = e.headers.get('x-rate-limit-reset') if e.headers else None
                    wait = max(5, int(reset) - int(time.time())) if reset and reset.isdigit() else 60
                    print(f'  rate limited; waiting {min(wait, 900)} s', flush=True)
                    self.sleep(min(wait, 900))
                    continue
                if e.code in (401, 403):
                    raise RuntimeError(f'X API refused the token ({e.code}). Check the bearer token and app permissions. {body}')
                if e.code == 402:
                    raise RuntimeError('X API: payment required / credits exhausted. Top up credits in console.x.com or stop here.')
                if e.code >= 500 and attempt < 4:
                    self.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f'X API error {e.code}: {body}')
        raise RuntimeError('X API kept failing after retries.')


def run(client, queries, start, end, max_posts, per_query, collector):
    records, logs, total = {}, [], 0
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d%H%M')
    for qi, q in enumerate(queries, 1):
        if total >= max_posts:
            logs.append({'session_id': f'X{stamp}_{qi:03d}', 'source_id': 'SRC_X', 'platform': 'X', 'exact_query': q,
                         'date_from': start, 'date_to': end, 'searched_at': now_iso(), 'result_order': 'reverse chronological',
                         'inspection_limit': f'{per_query} posts', 'inspected_count': 0, 'captured_count': 0,
                         'limitations': 'not run: batch --max-posts budget reached', 'collector_id': collector})
            continue
        session = f'X{stamp}_{qi:03d}'
        query = q if '-is:retweet' in q else f'({q}) -is:retweet'
        got, captured, token = 0, 0, None
        searched_at = now_iso()
        while got < per_query and total < max_posts:
            n = min(500, per_query - got, max_posts - total)
            if n < 10:  # the API minimum is 10; never overshoot the budget to satisfy it
                break
            res = client.search(query=query, start_time=f'{start}T00:00:00Z', end_time=f'{end}T23:59:59Z', max_results=n,
                                next_token=token, **{'tweet.fields': 'created_at,lang,conversation_id,referenced_tweets'})
            data = res.get('data', [])
            got += len(data)
            total += len(data)
            for t in data:
                rid = stable_id(t['id'])
                if rid in records:
                    seen = records[rid]['also_found_in_sessions']
                    if session != records[rid]['session_id'] and session not in seen.split('|'):
                        records[rid]['also_found_in_sessions'] = (seen + '|' + session).strip('|')
                    continue
                refs = {r['type']: r['id'] for r in t.get('referenced_tweets', [])}
                kind = 'reply' if 'replied_to' in refs else 'quote' if 'quoted' in refs else 'post'
                parent = stable_id(refs.get('replied_to') or refs.get('quoted')) if kind != 'post' else ''
                records[rid] = {'record_id': rid, 'source_id': 'SRC_X', 'session_id': session,
                                'original_post_url': f'https://x.com/i/web/status/{t["id"]}', 'posted_at': t.get('created_at', ''),
                                'collected_at': now_iso(), 'original_text': t.get('text', '').strip(),
                                'context_notes': {'reply': 'Reply; open the URL to read the parent post', 'quote': 'Quote post; open the URL for the quoted post', 'post': ''}[kind],
                                'translation_notes': '', 'language': '', 'claim_group_id': '', 'collector_id': collector,
                                'record_type': kind, 'parent_record_id': parent, 'zu_hint_score': zu_hint(t.get('text', '')),
                                'also_found_in_sessions': '', 'platform_lang_tag': t.get('lang', '')}
                captured += 1
            token = res.get('meta', {}).get('next_token')
            if not token or not data:
                break
        logs.append({'session_id': session, 'source_id': 'SRC_X', 'platform': 'X', 'exact_query': query,
                     'date_from': start, 'date_to': end, 'searched_at': searched_at, 'result_order': 'reverse chronological',
                     'inspection_limit': f'{per_query} posts (batch cap {max_posts})', 'inspected_count': got, 'captured_count': captured,
                     'limitations': 'X lang tags are platform guesses; deleted/protected posts not returned', 'collector_id': collector})
        print(f'[{qi}/{len(queries)}] {query}: {got} posts, {captured} new (running total {total}, ~USD {total * PRICE_PER_POST_USD:.2f})', flush=True)
    return list(records.values()), logs, total


def main(argv=None):
    load_env_file()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--queries', required=True, help='File: one X search query per line')
    p.add_argument('--start', required=True, help='YYYY-MM-DD (inclusive)')
    p.add_argument('--end', required=True, help='YYYY-MM-DD (inclusive)')
    p.add_argument('--max-posts', type=int, required=True, help='Hard cap on posts fetched in this run (controls cost)')
    p.add_argument('--per-query', type=int, default=500, help='Cap per query (default 500)')
    p.add_argument('--output', required=True)
    p.add_argument('--log', required=True)
    p.add_argument('--collector', required=True)
    p.add_argument('--token', default=os.environ.get('X_BEARER_TOKEN'), help='Or set X_BEARER_TOKEN')
    p.add_argument('--yes', action='store_true', help='Skip the cost confirmation prompt')
    a = p.parse_args(argv)
    if not a.token:
        sys.exit('ERROR: no X token. Put X_BEARER_TOKEN=... in the .env file, or pass --token.')
    for d in (a.start, a.end):
        datetime.strptime(d, '%Y-%m-%d')
    for f in (a.output, a.log):
        if Path(f).exists():
            sys.exit(f'ERROR: {f} already exists. Use a new batch filename.')
    queries = read_list(a.queries)
    if not queries:
        sys.exit('ERROR: no queries found.')
    worst = a.max_posts * PRICE_PER_POST_USD
    print(f'{len(queries)} queries; at most {a.max_posts} posts; worst-case cost about USD {worst:.2f} at USD {PRICE_PER_POST_USD}/post.')
    if not a.yes and input('Continue? [y/N] ').strip().lower() != 'y':
        sys.exit('Cancelled.')
    try:
        records, logs, total = run(XClient(a.token), queries, a.start, a.end, a.max_posts, a.per_query, a.collector)
    except RuntimeError as e:
        sys.exit(f'ERROR: {e}')
    write_csv(a.output, RAW_FIELDS, records)
    write_csv(a.log, LOG_FIELDS, logs)
    print(f'Done: {total} posts fetched (~USD {total * PRICE_PER_POST_USD:.2f}); {len(records)} unique records -> {a.output}')


if __name__ == '__main__':
    main()
