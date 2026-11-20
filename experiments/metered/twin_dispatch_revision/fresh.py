"""Use the archived support and future generators with a separate, fixed namespace."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'twin_integrated/src'))
import worlds
if __name__=='__main__':
    worlds.DATA=HERE
    worlds.CFG={**worlds.CFG,'namespace':477026381,
                'splits':{'confirmation':[51,48,4],'stress':[52,40,4]}}
    worlds.main()
