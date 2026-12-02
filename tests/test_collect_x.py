"""Offline tests for collect_x.py with fake API responses (no network, no token, no cost)."""
import io
import json
import sys
import unittest
import urllib.error
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collect_x as cx


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Fake:
    def __init__(self, pages=3, per_page=None, fail=None):
        self.calls, self.pages, self.per_page, self.fail = [], pages, per_page, fail

    def __call__(self, req, timeout=60):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(req.full_url).query))
        self.calls.append(q)
        assert req.headers['Authorization'] == 'Bearer TOKEN'
        if self.fail:
            raise urllib.error.HTTPError(req.full_url, self.fail, 'x', {}, io.BytesIO(b'{}'))
        page = int(q.get('next_token', '0'))
        n = int(q['max_results'])
        data = []
        for i in range(n):
            tid = f'{page}{i:04d}'
            t = {'id': tid, 'text': f'Ukhetho luyahlehliswa futhi {tid}', 'created_at': '2024-05-01T00:00:00.000Z', 'lang': 'und',
                 'author_id': 'SECRET_AUTHOR'}
            if i == 0:
                t['referenced_tweets'] = [{'type': 'replied_to', 'id': '999'}]
            data.append(t)
        meta = {'next_token': str(page + 1)} if page + 1 < self.pages else {}
        return FakeResponse(json.dumps({'data': data, 'meta': meta}).encode())


class XTests(unittest.TestCase):
    def client(self, fake):
        return cx.XClient('TOKEN', pause=0, opener=fake, sleeper=lambda s: None)

    def test_budget_cap_is_hard(self):
        fake = Fake(pages=10)
        recs, logs, total = cx.run(self.client(fake), ['ukhetho', 'ukuvota', 'IEC'], '2024-02-01', '2024-06-30', 125, 500, 'NM')
        self.assertLessEqual(total, 125)
        self.assertEqual(sum(int(c['max_results']) for c in fake.calls), total)
        self.assertIn('budget reached', logs[-1]['limitations'])
        self.assertTrue(all('-is:retweet' in c['query'] for c in fake.calls))
        self.assertEqual(fake.calls[0]['start_time'], '2024-02-01T00:00:00Z')

    def test_privacy_and_fields(self):
        recs, _, _ = cx.run(self.client(Fake(pages=1)), ['ukhetho'], '2024-02-01', '2024-06-30', 50, 50, 'NM')
        self.assertNotIn('SECRET_AUTHOR', json.dumps(recs))
        reply = [r for r in recs if r['record_type'] == 'reply'][0]
        self.assertEqual(reply['parent_record_id'], cx.stable_id('999'))
        self.assertTrue(reply['original_post_url'].startswith('https://x.com/i/web/status/'))
        self.assertEqual(recs[0]['language'], '')

    def test_payment_and_auth_errors_stop(self):
        for code in (401, 402, 403):
            with self.assertRaises(RuntimeError):
                cx.run(self.client(Fake(fail=code)), ['x'], '2024-02-01', '2024-06-30', 10, 10, 'NM')


if __name__ == '__main__':
    unittest.main()
