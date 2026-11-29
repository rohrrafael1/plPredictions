from datetime import date
import unittest
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import pandas as pd
from pandas.testing import assert_frame_equal
from download_data import ROOT, canonical, parse_season, download

class ParsingTests(unittest.TestCase):
    def test_invalid_goals_are_rejected_even_for_future_or_partial_results(self):
        for score in ([True, 0], [1.5, 0], [None, -1], [-1, 0]):
            with self.subTest(score=score), self.assertRaises(ValueError):
                parse_season({'matches':[dict(date='2027-01-01',team1='A',team2='B',score=score)]},
                             '2026-27',date(2026,11,10))

    def test_missing_scores_dates_and_empty_seasons(self):
        frame=parse_season({'matches':[dict(date='2024-08-01',team1='A',team2='B',score=[1,None])]},
                           '2024-25',date(2024,8,2))
        self.assertTrue(frame[['hg','ag','result']].isna().all().all())
        self.assertEqual(list(parse_season({'matches':[]},'2024-25',date(2024,8,2)).columns),
                         ['season','date','home','away','hg','ag','result'])
        for day in ('NaT','2024-08-01T12:00:00','2024-08-01T00:00:00Z'):
            with self.subTest(day=day), self.assertRaises(ValueError):
                parse_season({'matches':[dict(date=day,team1='A',team2='B')]},'2024-25',date(2024,8,2))

    def test_mixed_score_schemas_and_unreported_scores(self):
        payload = dict(matches=[
            dict(date='2024-08-01', team1='Arsenal FC', team2='Chelsea FC', score={'ft': [2, 1]}),
            dict(date='2024-08-02', team1='Chelsea FC', team2='Arsenal FC', score=[0, 0]),
            dict(date='2024-08-03', team1='Fulham FC', team2='Everton FC'),
            dict(date='2024-08-05', team1='Everton FC', team2='Fulham FC', score={'ft': [1, 0]}),
        ])
        frame = parse_season(payload, '2024-25', date(2024, 8, 3))
        self.assertEqual(frame.result[:2].tolist(), ['H', 'D'])
        self.assertTrue(frame.hg[2:].isna().all())
        self.assertTrue(frame.ag[2:].isna().all())
        self.assertEqual(frame.home[0], 'Arsenal')

    def test_legacy_rounds_schema(self):
        fixture = dict(date='2020-08-01', team1='Arsenal', team2='Chelsea', score={'ft': [1, 2]})
        frame = parse_season({'rounds': [{'matches': [fixture]}]}, '2020-21', date(2020, 8, 2))
        self.assertEqual(frame.result.iloc[0], 'A')

    def test_aliases_preserve_club_identity_across_seasons(self):
        pairs = [('Tottenham Hotspur', 'Tottenham Hotspur FC'),
                 ('AFC Bournemouth', 'Bournemouth'),
                 ('Hull City AFC', 'Hull'),
                 ('Brighton & Hove Albion FC', 'Brighton'),
                 ('Wolverhampton Wanderers FC', 'Wolves'),
                 ('West Bromwich Albion FC', 'West Brom')]
        for old, new in pairs:
            with self.subTest(old=old):
                self.assertEqual(canonical(old), canonical(new))

    def test_duplicate_and_invalid_results_are_rejected(self):
        fixture = dict(date='2020-08-01', team1='Arsenal', team2='Chelsea', score=[1, 2])
        with self.assertRaises(ValueError):
            parse_season({'matches': [fixture, fixture]}, '2020-21', date(2020, 8, 2))
        fixture['score'] = [-1, 2]
        with self.assertRaises(ValueError):
            parse_season({'matches': [fixture]}, '2020-21', date(2020, 8, 2))


class SnapshotTests(unittest.TestCase):
    def test_raw_checksums_and_normalized_snapshot_match_manifest(self):
        manifest=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
        frames=[]
        for item in manifest['files']:
            content=(ROOT/'data/raw'/f"{item['season']}.json").read_bytes()
            self.assertEqual(hashlib.sha256(content).hexdigest(),item['sha256'])
            frame=parse_season(json.loads(content),item['season'],date.fromisoformat(manifest['as_of']))
            self.assertEqual(len(frame),item['records'])
            self.assertEqual(int(frame.hg.notna().sum()),item['completed'])
            frames.append(frame)
        rebuilt=pd.concat(frames,ignore_index=True).sort_values(['date','home','away']).reset_index(drop=True)
        saved=pd.read_csv(ROOT/'data/matches.csv')
        assert_frame_equal(rebuilt,saved,check_dtype=False)
        completed=saved[saved.hg.notna() & saved.ag.notna()]
        self.assertEqual(len(completed),6130)
        self.assertEqual(completed.date.max(),'2026-09-20')

    def test_offline_mode_preserves_known_provenance_and_never_uses_network(self):
        content=json.dumps({'matches':[dict(date='2010-08-01',team1='A',team2='B',score=[1,0])]}).encode()
        for matching in (True,False):
            with self.subTest(matching=matching), TemporaryDirectory() as folder:
                root=Path(folder); (root/'raw').mkdir()
                (root/'raw/2010-11.json').write_bytes(content)
                original_time='2026-11-10T12:00:00+00:00'
                (root/'manifest.json').write_text(json.dumps({'files':[dict(season='2010-11',
                    sha256=hashlib.sha256(content).hexdigest() if matching else 'changed',
                    retrieved_at=original_time)]}))
                with patch('download_data.urllib.request.urlopen',side_effect=AssertionError('Unexpected network access')):
                    data=download(date(2010,11,10),offline=True,data_dir=root)
                self.assertEqual(data.result.tolist(),['H'])
                recorded=json.loads((root/'manifest.json').read_text())['files'][0]['retrieved_at']
                self.assertEqual(recorded,original_time if matching else None)
                self.assertTrue((root/'raw/LICENSE.md').exists())

    def test_offline_missing_snapshot_and_conflicting_modes_fail(self):
        with TemporaryDirectory() as folder:
            with patch('download_data.urllib.request.urlopen',side_effect=AssertionError('Unexpected network access')):
                with self.assertRaises(FileNotFoundError):
                    download(date(2010,11,10),offline=True,data_dir=folder)
                with self.assertRaises(ValueError):
                    download(date(2010,11,10),refresh=True,offline=True,data_dir=folder)


if __name__ == '__main__':
    unittest.main(verbosity=2)
