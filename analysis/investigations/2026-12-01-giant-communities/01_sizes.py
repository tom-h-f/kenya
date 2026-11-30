"""Community sizes per daily run: how often does Leiden return giants?

    cd analysis && uv run python investigations/2026-12-01-giant-communities/01_sizes.py
"""

from kma import db

con = db.connect()
members = (f"read_parquet('r2://{db.BUCKET}/coord2/platform=x/kind=daily_members/*/*.parquet', "
           "union_by_name=true)")
print(con.sql(f"""
WITH s AS (SELECT run_id, community, count(*) n FROM {members} GROUP BY 1, 2)
SELECT run_id, count(*) communities, sum(n) accounts, max(n) biggest,
       list(n ORDER BY n DESC)[1:5] top5,
       round(max(n)::DOUBLE / sum(n), 3) top_frac,
       count(*) FILTER (WHERE n >= 100) n_ge100
FROM s GROUP BY 1 ORDER BY 1
""").df().to_string())
