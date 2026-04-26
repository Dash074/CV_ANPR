# Cloud Deployment Architecture

## Target Stack

- Containerized inference API using FastAPI
- Docker image stored in cloud container registry
- Kubernetes deployment for scaling (optional but provided)
- Object storage for model artifacts and logs
- Monitoring with cloud-native metrics and traces

## Suggested Architectures

### AWS

- API: EKS or ECS Fargate
- Registry: ECR
- Artifacts: S3
- Monitoring: CloudWatch + Prometheus/Grafana
- CI/CD: GitHub Actions to ECR and EKS

### GCP

- API: GKE or Cloud Run
- Registry: Artifact Registry
- Artifacts: GCS
- Monitoring: Cloud Monitoring
- CI/CD: GitHub Actions to GCP Workload Identity

### Azure

- API: AKS or Container Apps
- Registry: ACR
- Artifacts: Blob Storage
- Monitoring: Azure Monitor + Application Insights
- CI/CD: GitHub Actions or Azure DevOps

## MLOps Monitoring Targets

- API latency (p50/p95/p99)
- Throughput (requests/sec)
- Recognition quality (character and full-plate accuracy)
- Drift signals (plate pattern distribution change)
- Error rate and failed decodes
