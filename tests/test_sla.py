import unittest
import sla

class TestSLA(unittest.TestCase):
    def test_repeatable(self):
        self.assertTrue(sla.generate().equals(sla.generate()))

    def test_split(self):
        train, valid, test = sla.split(sla.generate())
        self.assertEqual([len(x) for x,y in (train,valid,test)], [1800,600,600])
        self.assertLess(train[0].index.max(),valid[0].index.min())
        self.assertLess(valid[0].index.max(),test[0].index.min())
        self.assertNotIn('breach',train[0])

    def test_unseen_category(self):
        train, valid, _ = sla.split(sla.generate())
        p = sla.preprocess().fit(train[0])
        out = p.transform(valid[0].assign(category='New', queue=float('nan')))
        self.assertTrue(sla.np.isfinite(out).all())

    def test_matrix(self):
        row = sla.metrics([0,0,1,1],sla.np.array([.1,.8,.2,.5]),.5)
        self.assertEqual([row[k] for k in ['TN','FP','FN','TP']],[1,1,1,1])
