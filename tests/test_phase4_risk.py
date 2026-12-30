import json
import sys
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from phase4_risk import DirectionalRisk, direction, entropy_score, features, tolerance


class TestPhase4(unittest.TestCase):
    def test_boundary(self):
        for y in range(0,401):
            for c in [0,4.99,5,20,25,30,80,120,0.8*y,1.2*y,y+5,max(y-5,0)]:
                expected = abs(c-y)>=max(5,0.2*y)
                self.assertEqual(direction(c,y)!='acceptable',expected)
        self.assertEqual(direction(80,100),'under')
        self.assertEqual(direction(120,100),'over')
        self.assertEqual(direction(0,5),'under')
        self.assertEqual(direction(5,0),'over')

    def test_tail_identity(self):
        # Rational grid, exact integer cross multiplication.
        for y in range(301):
            for c in range(401):
                if y<=c-5 and 6*y<=5*c:
                    label='over'
                elif y>=c+5 and 4*y>=5*c:
                    label='under'
                else:
                    label='acceptable'
                self.assertEqual(direction(c,y),label)

    def test_tolerance(self):
        self.assertEqual([tolerance(c) for c in [0,25,100]],[5,5,20])
        self.assertEqual(entropy_score(9,2),4)
        self.assertEqual(entropy_score(99,0),0)
        for v in [-1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):
                tolerance(v)

    def test_bank(self):
        rows=[('a',10,0,(0,1)),('b',10,10,(1,1)),('c',10,20,(2,1))]
        model=DirectionalRisk(rows,1,2)
        p=model.predict(10,(0,1))
        self.assertAlmostEqual(sum(p.values()),1)
        self.assertAlmostEqual(p['over'],5/9)
        self.assertAlmostEqual(p['under'],2/9)
        self.assertEqual(DirectionalRisk(rows[::-1],1,2).predict(10,(0,1)),p)
        self.assertEqual(DirectionalRisk(rows,1,0).predict(0,(0,1))['acceptable'],1)
        self.assertEqual(DirectionalRisk(rows,1,0).predict(100,(2,1))['under'],1)
        for bad in [rows+rows,[],[('a',5,0,(float('nan'),))]]:
            with self.assertRaises(ValueError):
                DirectionalRisk(bad,1,0)

    def test_config(self):
        cfg=json.loads((ROOT/'configs/phase4-design.json').read_text())
        self.assertEqual(len(features(10,0.2,0.1,1)),len(cfg['risk']['features']))
        self.assertEqual(cfg['review_percent'],10)
        self.assertFalse(cfg['remote_run_authorized_by_config'])
        self.assertTrue(cfg['external_cohorts_zero_training_exposure'])
        self.assertEqual(cfg['external_evaluation_cohorts'], ['adbc','du','petite_yeast','rodrigues'])


if __name__=='__main__':
    unittest.main()
