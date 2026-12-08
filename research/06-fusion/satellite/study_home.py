"""Read the original evaluation grid location without storing personal coordinates."""
import json
from pathlib import Path
from models import CENTER,pixel
from evaluate import HALF_SCORE
a=json.loads((Path(__file__).resolve().parents[3]/".location.json").read_text())
x,y=pixel(a["latitude"],a["longitude"])
HOME=y-CENTER[1]+HALF_SCORE,x-CENTER[0]+HALF_SCORE
