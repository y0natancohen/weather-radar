from study_surface import *
fit_data=json.loads((HERE/"locked.json").read_text())["fit"]
arms=[("radar",0),("wind_shift",-.10),("speed_only",-.10),("wind_only",-.10),("stale_wind",-.10),("bounded_wind",-.10)]
if __name__=="__main__":
    for split in ("dev","selection","blind"):
        nums,errs=evaluate(split,arms,fit_data)
        d=summary(nums,arms)
        dump("ablation-"+split+".json",dict(arms=d,errors=errs))
        print(split, [(a,round(d[str(a)]["delta"]["gain15"],6)) for a in arms],flush=True)
