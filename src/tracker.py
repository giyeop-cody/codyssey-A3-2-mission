"""Simple center-distance multi-object tracker with explicit ID lifecycle."""
from dataclasses import dataclass, field
import math
@dataclass
class Track:
    id:int; bbox:tuple; missed:int=0; age:int=1; recent:list=field(default_factory=list)
    @property
    def center(self):
        x1,y1,x2,y2=self.bbox; return ((x1+x2)/2, (y1+y2)/2)
class Tracker:
    def __init__(self,max_dist=50,max_age=25,min_hits=1):
        self.max_dist=max_dist; self.max_age=max_age; self.min_hits=min_hits; self.next_id=1; self.tracks=[]; self.frame=0
    def update(self,detections):
        self.frame+=1; detections=list(detections); pairs=[]; used_t=set(); used_d=set()
        candidates=[]
        for ti,t in enumerate(self.tracks):
            for di,d in enumerate(detections):
                x1,y1,x2,y2=d[:4]; c=((x1+x2)/2,(y1+y2)/2); tc=t.center
                candidates.append((math.dist(tc,c),ti,di))
        for dist,ti,di in sorted(candidates):
            if dist<=self.max_dist and ti not in used_t and di not in used_d:
                pairs.append((ti,di)); used_t.add(ti); used_d.add(di)
        for ti,di in pairs:
            t=self.tracks[ti]; t.bbox=tuple(detections[di][:4]); t.missed=0; t.age+=1; t.recent.append((self.frame,*t.center)); t.recent=t.recent[-10:]
        for i,t in enumerate(self.tracks):
            if i not in used_t: t.missed+=1
        self.tracks=[t for t in self.tracks if t.missed<=self.max_age]
        for di,d in enumerate(detections):
            if di not in used_d:
                x1,y1,x2,y2=d[:4]; t=Track(self.next_id,tuple(d[:4])); self.next_id+=1; t.recent=[(self.frame,*t.center)]; self.tracks.append(t)
        return list(self.tracks)
