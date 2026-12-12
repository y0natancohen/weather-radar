"""Download October–November additional panel and build separate as-of export."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import datetime,timedelta
from download import fetch
import signals
if __name__=='__main__':
    start=datetime(2026,10,10)
    times=[start+timedelta(hours=12*i) for i in range(88)]
    with ThreadPoolExecutor(4) as pool:
        counts=Counter(pool.map(fetch,times))
    print('Second sounding retrieval', counts,flush=True)
    signals.main(True)
