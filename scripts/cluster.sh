#!/usr/bin/env bash
# Create or delete the local cluster. Usage: scripts/cluster.sh up|down
set -euo pipefail
cd "$(dirname "$0")/.."
export KUBECONFIG="$PWD/kubeconfig"   # never touches the default kubeconfig
KIND=bin/kind.exe; [ -x "$KIND" ] || KIND=bin/kind
NAME=genesis-batch
IMAGE=genesis-molbatch:0.1

case "${1:-}" in
up)
  "$KIND" get clusters | grep -qx "$NAME" ||
    "$KIND" create cluster --config k8s/kind-cluster.yaml --kubeconfig "$KUBECONFIG" --wait 180s
  GPU_NODE=$(kubectl get nodes -l pool=gpu -o jsonpath='{.items[0].metadata.name}')
  kubectl taint node "$GPU_NODE" pool=gpu:NoSchedule --overwrite
  # Simulated GPUs: advertise an extended resource on the node status. No device exists.
  kubectl patch node "$GPU_NODE" --subresource=status --type=json \
    -p '[{"op":"add","path":"/status/capacity/example.com~1gpu","value":"4"}]'
  docker build -t "$IMAGE" .
  "$KIND" load docker-image "$IMAGE" --name "$NAME" \
    --nodes "$(kubectl get nodes -l pool -o jsonpath='{.items[*].metadata.name}' | tr ' ' ',')"
  kubectl apply -f k8s/base.yaml
  kubectl -n genesis rollout status deploy/minio --timeout=300s
  kubectl get nodes -L pool -o custom-columns='NAME:.metadata.name,POOL:.metadata.labels.pool,GPU:.status.allocatable.example\.com/gpu,TAINTS:.spec.taints[*].key'
  ;;
down)
  "$KIND" delete cluster --name "$NAME" --kubeconfig "$KUBECONFIG"
  ;;
*)
  echo "usage: $0 up|down" >&2; exit 2 ;;
esac
