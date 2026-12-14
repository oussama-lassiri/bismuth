"""Repeat the charm analysis for the periodic light solves, including reduced deflation."""
from pathlib import Path
src=Path('tolerancescore.py').read_text().replace('tight/','tightlight/').replace('sap0/','saplight/')
src=src.replace('cf1cd9979bef2a0f944b46baf4e6ca6a15e5d8749f52644f13dd407fef5f2f4a',
    '8ae133d71f027b77df5b37e6d8974fe65a33bb4fb6cee1665e121a19d882ed1c')
src=src.replace("ref=next(iter(fields.values()))","""dfl='dfl12/prop/Em1Per_n1.s0'
assert sha(dfl)=='2fc793aca18f5a826cbbe4f910faffc540cdcc58d525f2b16090301856956925'
fields['openqcd_dfl12_1e-10']=read(dfl,28)
ref=next(iter(fields.values()))""")
exec(compile(src,'lightscore','exec'))
