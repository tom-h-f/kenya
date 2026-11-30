"""Groups the production rule alerted on, with members, as the recall set.

    cd analysis && uv run python investigations/2026-12-01-giant-communities/03_real_groups.py
"""

from datetime import datetime, timedelta
from pathlib import Path

from kma import db

out = Path(__file__).parent / "out"
out.mkdir(exist_ok=True)
con = db.connect()
frame = con.sql(f"""
SELECT run_id, listing_run, candidate_id, status, size, band, rationale, members
FROM read_parquet('r2://{db.BUCKET}/leads/platform=x/kind=verdicts/dt=*/*.parquet', union_by_name=true)
WHERE worth_a_look AND mode = 'production'
ORDER BY run_id
""").df()
frame["end"] = [(datetime.strptime(r[:8], "%Y%m%d") - timedelta(days=1)).date().isoformat()
                for r in frame["listing_run"]]
frame.to_parquet(out / "real_groups.parquet")
print(frame.drop(columns="members").to_string())
