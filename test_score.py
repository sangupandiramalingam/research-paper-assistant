import unittest
from score import score


class ReviewTests(unittest.TestCase):
    def test_strict_accuracy(self):
        items = [{'question':str(i)} for i in range(3)]
        rows = [dict(item, verdict=v, generated_answer='answer', reason='reviewed', error='')
                for item,v in zip(items,['correct','partial','abstained'])]
        self.assertEqual(score(rows,items)['strict_accuracy'],1/3)
        with self.assertRaises(ValueError):
            score(rows[::-1],items)

    def test_incomplete_or_failed(self):
        with self.assertRaises(ValueError):
            score([], [{}])
        with self.assertRaises(ValueError):
            score([dict(verdict='correct',error='timeout',reason='x',generated_answer='')],[{}])
