"""Offline tests for collect_youtube.py using fake API responses (no network, no key)."""
import csv
import io
import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collect_youtube as cy


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def ok(obj):
    return FakeResponse(json.dumps(obj).encode())


def err(url, reason):
    body = json.dumps({'error': {'errors': [{'reason': reason}]}}).encode()
    return urllib.error.HTTPError(url, 403, 'Forbidden', {}, io.BytesIO(body))


def snippet(title, date):
    return {'title': title, 'description': 'ukuthi abantu bavote', 'publishedAt': date}


def fake_opener(url, timeout=30):
    path = urllib.parse.urlparse(url).path.rsplit('/', 1)[-1]
    q = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlparse(url).query).items()}
    if path == 'search':
        return ok({'items': [{'id': {'videoId': f'VIDEO{i:06d}'}, 'snippet': snippet(f'Ukhetho video {i}', '2024-05-01T10:00:00Z')} for i in range(2)]})
    if path == 'channels':
        assert q.get('forHandle') == '@TestChannel' or q.get('id', '').startswith('UC')
        return ok({'items': [{'id': 'UC' + 'x' * 22, 'snippet': {'title': 'Test Channel'}, 'contentDetails': {'relatedPlaylists': {'uploads': 'UUtest'}}}]})
    if path == 'playlistItems':
        items = []
        for i, (date, title) in enumerate([('2024-07-10T00:00:00Z', 'Ukhetho after window'), ('2024-05-20T00:00:00Z', 'Ukhetho 2024 imiphumela'),
                                           ('2024-05-10T00:00:00Z', 'Music show'), ('2024-01-01T00:00:00Z', 'Ukhetho too old'),
                                           ('2023-12-01T00:00:00Z', 'never reached')]):
            items.append({'snippet': {'title': title, 'description': '', 'publishedAt': date},
                          'contentDetails': {'videoId': f'CHVID{i:06d}', 'videoPublishedAt': date}})
        return ok({'items': items})
    if path == 'videos':
        ids = q['id'].split(',')
        return ok({'items': [{'id': v, 'snippet': snippet('Listed video', '2024-05-05T00:00:00Z')} for v in ids if v != 'GONEGONE000']})
    if path == 'commentThreads':
        vid = q['videoId']
        if vid == 'VIDEO000001':
            raise err(url, 'commentsDisabled')
        items = [{'snippet': {'totalReplyCount': 2 if i == 0 else 0,
                              'topLevelComment': {'id': f'{vid}_C{i}', 'snippet': {'textOriginal': f'Amavoti akukho futhi {i}',
                                                                                   'publishedAt': '2024-05-02T10:00:00Z' if i else '2025-01-01T00:00:00Z',
                                                                                   'authorDisplayName': 'SECRET NAME'}}}} for i in range(3)]
        return ok({'items': items})
    if path == 'comments':
        pid = q['parentId']
        return ok({'items': [{'id': f'{pid}_R{i}', 'snippet': {'textOriginal': f'Cha, akusilo iqiniso {i}', 'publishedAt': '2024-05-03T00:00:00Z',
                                                                 'authorDisplayName': 'OTHER SECRET'}} for i in range(2)]})
    raise AssertionError(url)


class CollectTests(unittest.TestCase):
    def yt(self, opener=fake_opener):
        return cy.YouTube('KEY', pause=0, opener=opener)

    def test_search_mode_dedupes_skips_and_drops_author(self):
        recs, logs, _ = cy.run(self.yt(), 'search', ['ukhetho 2024', 'ukuvota'], '2024-03-01', '2024-06-30', 5, 10, 'NM')
        self.assertEqual(len(recs), 5)  # 2 videos + 3 comments on VIDEO000000; second query only duplicates
        self.assertEqual(len(logs), 2)
        self.assertIn('VIDEO000001:commentsDisabled', logs[0]['limitations'])
        self.assertTrue(all(r['also_found_in_sessions'] for r in recs))
        self.assertNotIn('SECRET', json.dumps(recs))
        self.assertTrue(all(r['language'] == '' for r in recs))
        comment = [r for r in recs if r['record_type'] == 'comment'][0]
        self.assertIn('&lc=', comment['original_post_url'])
        self.assertGreater(comment['zu_hint_score'], 0)

    def test_channel_mode_window_keywords_and_replies(self):
        recs, logs, _ = cy.run(self.yt(), 'channels', ['@TestChannel'], '2024-02-01', '2024-06-30', 25, 10, 'NM',
                            keywords=['ukhetho'], include_replies=True, max_replies=5)
        videos = [r for r in recs if r['record_type'] == 'video']
        self.assertEqual([v['context_notes'] for v in videos], ['Video title and description'])
        self.assertIn('imiphumela', videos[0]['original_text'])  # only the in-window election video
        replies = [r for r in recs if r['record_type'] == 'reply']
        self.assertEqual(len(replies), 2)
        parent = [r for r in recs if r['record_type'] == 'comment' and r['record_id'] == replies[0]['parent_record_id']]
        self.assertEqual(len(parent), 1)
        self.assertNotIn('SECRET', json.dumps(recs))
        self.assertIn('Test Channel', logs[0]['exact_query'])

    def test_comment_window_filter(self):
        recs, _, _ = cy.run(self.yt(), 'channels', ['https://www.youtube.com/@TestChannel'], '2024-02-01', '2024-06-30', 25, 10, 'NM',
                         keywords=['ukhetho'], comment_window=True)
        self.assertEqual(len([r for r in recs if r['record_type'] == 'comment']), 2)  # the 2025 comment is dropped

    def test_video_mode_accepts_urls_and_reports_missing(self):
        items = ['https://www.youtube.com/watch?v=AAAAAAAAAAA&t=5', 'https://youtu.be/BBBBBBBBBBB', 'GONEGONE000']
        recs, logs, _ = cy.run(self.yt(), 'videos', items, '2024-02-01', '2024-06-30', 25, 10, 'NM')
        self.assertEqual(len([r for r in recs if r['record_type'] == 'video']), 2)
        self.assertIn('GONEGONE000:unavailable', logs[0]['limitations'])
        with self.assertRaises(ValueError):
            cy.video_id('not a link')

    def test_quota_stops_cleanly(self):
        def quota(url, timeout=30):
            raise err(url, 'quotaExceeded')
        with self.assertRaises(RuntimeError):
            cy.run(self.yt(quota), 'search', ['x'], '2024-03-01', '2024-06-30', 5, 10, 'NM')

    def test_quota_after_first_query_keeps_finished_queries(self):
        calls = {'search': 0}
        def opener(url, timeout=30):
            if urllib.parse.urlparse(url).path.endswith('/search'):
                calls['search'] += 1
                if calls['search'] > 1:
                    raise err(url, 'quotaExceeded')
            return fake_opener(url, timeout)
        recs, logs, stopped = cy.run(self.yt(opener), 'search', ['ukhetho 2024', 'ukuvota', 'amavoti'], '2024-03-01', '2024-06-30', 5, 10, 'NM')
        self.assertEqual(len(logs), 1)
        self.assertEqual(stopped['done'], 1)
        self.assertEqual(stopped['remaining'], ['ukuvota', 'amavoti'])
        self.assertTrue(recs and all(r['session_id'] == logs[0]['session_id'] for r in recs))

    def test_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / 'a.csv'
            cy.write_csv(p, cy.RAW_FIELDS, [])
            with self.assertRaises(ValueError):
                cy.write_csv(p, cy.RAW_FIELDS, [])
            with p.open(encoding='utf-8-sig') as f:
                self.assertEqual(next(csv.reader(f)), cy.RAW_FIELDS)


if __name__ == '__main__':
    unittest.main()
