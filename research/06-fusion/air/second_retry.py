"""Retry incomplete second-season profiles once with fewer concurrent transfers."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import datetime,timedelta
from download import fetch,RAW
import signals
if __name__=='__main__':
    times=[datetime(2026,10,10)+timedelta(hours=12*i) for i in range(88)]
    times=[t for t in times if not (RAW/(t.strftime('%Y%m%d%H')+'.csv')).exists()]
    with ThreadPoolExecutor(2) as pool: print(Counter(pool.map(fetch,times)),flush=True)
    signals.main(True)
