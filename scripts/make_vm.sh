#!/usr/bin/env bash
# S0.2: create one spot GPU VM (the project quota allows one GPU at a time).
#   scripts/make_vm.sh a100 [name]     # a2-highgpu-1g: 1x A100 40GB, 12 vCPU  (training + A100 benchmark)
#   scripts/make_vm.sh l4   [name]     # g2-standard-4: 1x L4 24GB             (inference benchmark)
# Tries each us-central1 zone until one has capacity. The VM stops itself after 8 hours (--max-run-duration);
# scripts/idle_watchdog.sh stops it sooner when the GPU sits idle.
set -euo pipefail
KIND=${1:?usage: make_vm.sh a100|l4 [name]}
NAME=${2:-adaptai-$KIND}
PROJECT=${PROJECT:-adaptai-coms4995}
IMAGE_FAMILY=${IMAGE_FAMILY:-common-cu129-ubuntu-2204-nvidia-580}
case "$KIND" in
  a100) TYPE=a2-highgpu-1g; ZONES=${ZONES:-"us-central1-a us-central1-b us-central1-c us-central1-f"} ;;
  l4)   TYPE=g2-standard-4; ZONES=${ZONES:-"us-central1-a us-central1-b us-central1-c"} ;;
  *) echo "unknown kind: $KIND" >&2; exit 2 ;;
esac
for ZONE in $ZONES; do
  echo "Trying $TYPE (spot) in $ZONE ..."
  if gcloud compute instances create "$NAME" --project "$PROJECT" --zone "$ZONE" --machine-type "$TYPE" \
      --provisioning-model=SPOT --instance-termination-action=STOP --max-run-duration=8h \
      --image-family "$IMAGE_FAMILY" --image-project deeplearning-platform-release \
      --boot-disk-size=200GB --boot-disk-type=pd-balanced \
      --metadata=install-nvidia-driver=True --scopes=cloud-platform; then
    echo "Created $NAME in $ZONE. Connect with: gcloud compute ssh $NAME --zone $ZONE --project $PROJECT"
    exit 0
  fi
done
echo "No zone had spot capacity for $TYPE. Retry later or set ZONES=..." >&2
exit 1
