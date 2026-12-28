"""Subtract only the recorded overlap of job T14 rack with the operating system suspension.
Windows Kernel-Power 42 and Power-Troubleshooter 1 on 20 December, UTC+08:00.
The latter issued sleep at 01:06:11 and resumed at 14:00:21. Kernel event 42 was at 01:06:14.
The later of the job file time and the sleep boundary is used, preserving process clock drift.
"""
from datetime import datetime
def excluded(r):
    if (r['n'],r['m'])!=('T14','rack'):return 0.
    t=datetime.fromisoformat(r['first_job_utc'])
    suspended=datetime.fromisoformat('2026-12-20T01:06:14+08:00')
    wake=datetime.fromisoformat('2026-12-20T14:00:21+08:00')
    dt=(wake-max(suspended,t)).total_seconds()
    assert 0<dt<r['runtime'] and r['runtime']-dt>0
    return dt
def charged(r):return r['runtime']-excluded(r)
