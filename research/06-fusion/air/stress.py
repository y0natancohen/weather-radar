"""Check whether the locked incremental signal survives a realistic slowdown or stale-weather control."""
from air_study import HERE,run,write
from signals import timestamps,build_rows
import json

def main():
    lock=json.loads((HERE/'locked.json').read_text())
    result={}
    for label,options in [('delayed',{'metar_lag':60,'sonde_lag':390}),('stale48',{'shift_hours':48})]:
        rows=build_rows(timestamps(),**options)
        rows={r['origin']:{k:v for k,v in r.items() if v is not None and k not in ('origin','metar_utc','sonde_nominal_utc')} for r in rows}
        run_result=run('blind',{'parent':[],'winner':lock['terms']},overrides=rows)
        result[label]=dict(delta=run_result['arms']['winner']['delta'],metar_available=run_result['metar_available'],sonde_available=run_result['sonde_available'])
    write('timing-stress',result)
if __name__=='__main__':main()
