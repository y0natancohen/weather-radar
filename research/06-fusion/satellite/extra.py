from acquire import BANK,fetch,ThreadPoolExecutor,datetime,timedelta
from pathlib import Path
from time import sleep
def extra():
    for split in ("dev","selection"):
        for p in sorted((BANK/split).glob("*.npz")):
            if int(p.stem[8:10])%6==0: yield p.stem,"li30"
    for start in (datetime(2025,10,27),datetime(2026,3,16)):
        for i in range(1,28*4):
            stamp=(start+timedelta(hours=i*6)).strftime("%Y%m%d%H%M")
            for name in ("ir30","ir60","wv45","li30"):
                yield stamp,name
if __name__=="__main__":
    with ThreadPoolExecutor(4) as pool:
        statuses=list(pool.map(fetch,extra()))
    print(sum(statuses),len(statuses),flush=True)
