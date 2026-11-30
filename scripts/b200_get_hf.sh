#!/usr/bin/env bash
# Download + unpack every <prefix>/<folder> of an HF dataset repo into data/v2/<prefix>/ (B200), only folders whose
# manifest.jsonl is uploaded. Skips folders already checked (.verified); re-run to pick up new folders.
#   bash scripts/b200_get_hf.sh yrpark/seg-loom-3 train_mix
#   bash scripts/b200_get_hf.sh yrpark/seg-loom-real3 train_real3
REPO=$1; PRE=$2
cd ~/yuri/seg-loom-v2
HF=$(dirname "$(which python)")/hf
for f in $(python -c "
from huggingface_hub import HfApi
fs = HfApi().list_repo_files('$REPO', repo_type='dataset')
print(' '.join(sorted({p.split('/')[1] for p in fs if p.startswith('$PRE/') and p.endswith('manifest.jsonl')})))"); do
  d=data/v2/$PRE/$f
  [ -f $d/.verified ] && continue
  echo "$(date '+%F %T') download $PRE/$f"
  for i in 1 2 3; do $HF download $REPO --repo-type dataset --include "$PRE/$f/*" --local-dir data/v2 --max-workers 16 >/dev/null 2>&1 && break; sleep 60; done
  if [ ! -f $d/.unpacked ]; then
    (for t in $d/*.tar; do tar xf $t --no-same-owner -C $d || exit 1; done) && touch $d/.unpacked || { echo "unpack $f FAILED"; continue; }
  fi
  n_man=$(wc -l < $d/manifest.jsonl); n_dir=$(ls $d/episodes | grep -vc '\.tmp$')
  bad=$(for e in $(ls $d/episodes | grep -v '\.tmp$'); do for x in meta.json arrays.npz frames.npz; do [ -f $d/episodes/$e/$x ] || echo $e; done; done | sort -u | wc -l)
  cm=$(python -c "import json; print(json.load(open('$d/config.json')).get('camera_model'))")
  if [ "$n_man" = "$n_dir" ] && [ "$bad" = 0 ] && [ "$cm" = 2 ]; then
    echo "{\"episodes\": $n_dir, \"time\": \"$(date '+%F %T')\"}" > $d/.verified
    rm -f $d/*.tar
    echo "$(date '+%F %T') verified $PRE/$f: $n_dir episodes, camera_model $cm"
  else
    echo "$(date '+%F %T') CHECK FAILED $PRE/$f: manifest $n_man dirs $n_dir incomplete $bad camera_model $cm"
  fi
done
echo "DONE $PRE"
