"""Create a review sheet or score explicitly reviewed answers."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).parent


def score(rows, questions):
    if not questions or len(rows) != len(questions):
        raise ValueError('Review the full question set')
    counts = dict(correct=0, incorrect=0, partial=0, abstained=0, error=0)
    for row, item in zip(rows, questions):
        if any(row[key] != str(value) for key,value in item.items()):
            raise ValueError('Reference or question mismatch')
        verdict = row['verdict']
        if verdict not in counts or not row['reason'].strip():
            raise ValueError('Each answer needs a verdict and reason')
        if bool(row['error']) != (verdict == 'error'):
            raise ValueError('Generation failure status mismatch')
        if not row['generated_answer'].strip() and verdict == 'correct':
            raise ValueError('Missing answer')
        counts[verdict] += 1
    return dict(total=len(rows), **counts, strict_accuracy=counts['correct']/len(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path, nargs='?', default=ROOT/'review.json')
    parser.add_argument('--prepare', type=Path, help='Create a fresh review from a results CSV')
    args = parser.parse_args()
    if args.prepare:
        with args.prepare.open(encoding='utf-8-sig',newline='') as stream:
            rows = [dict(row, verdict='', reason='') for row in csv.DictReader(stream)]
        with args.file.open('x',encoding='utf8') as out:
            json.dump(rows,out,ensure_ascii=False,indent=2)
    else:
        questions = json.loads((ROOT/'test_questions.json').read_text(encoding='utf8'))
        print(json.dumps(score(json.loads(args.file.read_text(encoding='utf8')),questions),indent=2))
