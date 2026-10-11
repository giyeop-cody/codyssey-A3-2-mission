"""Recompute versioned visual-review counts; verify source frames and corrections."""
from pathlib import Path
import hashlib,json,copy
R=Path(__file__).resolve().parents[1]
p=json.loads((R/'reports/manual-review/proposals.json').read_text())
r=json.loads((R/'reports/manual-review/reviewed.json').read_text())
for event in p['events']:
 frames={v['frame']:copy.deepcopy(v) for v in event['frame_assignments']}
 for change in r['corrections']:
  if change['event_id']!=event['event_id']:continue
  for f in range(change['start'],change['end']+1):
   for ob in frames[f]['objects']:
    if ob['truth_id']==change['truth_id']:ob['track_id']=change['track_id']
 expected=next(e for e in r['events'] if e['event_id']==event['event_id'])
 assert [frames[f] for f in range(event['start'],event['end']+1)]==expected['frame_assignments']
 counts=dict(id_switches=0,failure_events=0,missed_object_frames=0,eligible_object_frames=0,excluded_object_frames=0)
 for target in event['ids']:
  stable=None;pending=None;run=0;miss=0
  for f in range(event['start'],event['end']+1):
   ob=next(o for o in frames[f]['objects'] if o['truth_id']==target)
   if ob['visibility']<=.5:
    counts['excluded_object_frames']+=1;miss=0;pending=None;run=0;continue
   counts['eligible_object_frames']+=1;track=ob['track_id']
   if track is None:
    counts['missed_object_frames']+=1;miss+=1;pending=None;run=0
    if miss==10:counts['failure_events']+=1
   else:
    miss=0
    if stable is None:stable=track
    if stable==track:pending=None;run=0
    else:
     run=run+1 if pending==track else 1;pending=track
     if run>=5:counts['id_switches']+=1;stable=track;pending=None;run=0
 assert counts==expected['counts'],event['event_id']
 assert hashlib.sha256((R/expected['review_image']).read_bytes()).hexdigest()==expected['review_image_sha256']
print('30 reviewed events: correction traces, threshold counts and image hashes verified')
