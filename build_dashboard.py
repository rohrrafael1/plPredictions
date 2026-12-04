"""Regenerate the offline dashboard from the saved report, without refitting."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
report=json.loads((ROOT/'reports'/'report.json').read_text(encoding='utf-8'))
template=(ROOT/'dashboard.template.html').read_text(encoding='utf-8')
(ROOT/'dashboard.html').write_text(template.replace('__REPORT_JSON__',json.dumps(report).replace('</','<\\/')),encoding='utf-8')
print('Dashboard regenerated.')
