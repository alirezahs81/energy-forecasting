# Deployment Guide

## Prerequisites

- Docker 24.0+
- Docker Compose 2.20+
- Kubernetes 1.28+ (for production)
- NVIDIA GPU drivers (for training)
- 16GB+ RAM, 4+ CPU cores

## Quick Start (Docker Compose)

### Development
```bash
# Clone repository
git clone https://github.com/alirezahs81/energy-forecasting.git
cd energy-forecasting

# Download data
make download-data

# Start all services
docker-compose -f docker/docker-compose.yml up -d

# View logs
make docker-logs
```

### With Monitoring Stack
```bash
# Start with Prometheus, Grafana, Alertmanager
docker-compose -f docker/docker-compose.yml -f docker/docker-compose.monitoring.yml up -d

# Access dashboards
# Grafana: http://localhost:3000 (admin/admin)
# Prometheus: http://localhost:9090
# Alertmanager: http://localhost:9093
```

## Production Deployment (Kubernetes)

### Prerequisites
```bash
# Install kubectl, helm
# Configure kubeconfig for your cluster

# Create namespaces
kubectl create namespace energy-forecasting
kubectl create namespace monitoring
```

### Secrets
```bash
# Create secrets from .env.example
kubectl create secret generic energy-forecasting-secrets \
  --from-literal=GRAFANA_PASSWORD=your-password \
  --from-literal=SLACK_WEBHOOK_URL=your-webhook \
  --from-literal=SMTP_HOST=smtp.gmail.com \
  --from-literal=SMTP_USER=your-email \
  --from-literal=SMTP_PASS=your-app-password \
  -n energy-forecasting
```

### Deploy with Helm (Recommended)
```bash
# Add Helm repo
helm repo add energy-forecasting https://alirezahs81.github.io/energy-forecasting-helm

# Install
helm install energy-forecasting energy-forecasting/energy-forecasting \
  --namespace energy-forecasting \
  --set image.tag=v1.0.0 \
  --set ingress.enabled=true \
  --set ingress.host=api.energy-forecasting.com
```

### Manual Kubernetes Deployment

#### API Deployment
```yaml
# k8s/production/api-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: energy-forecasting-api
  namespace: energy-forecasting
spec:
  replicas: 3
  selector:
    matchLabels:
      app: energy-forecasting-api
  template:
    metadata:
      labels:
        app: energy-forecasting-api
    spec:
      containers:
      - name: api
        image: your-registry/energy-forecasting-api:v1.0.0
        ports:
        - containerPort: 8000
        envFrom:
        - secretRef:
            name: energy-forecasting-secrets
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
          limits:
            memory: "4Gi"
            cpu: "2000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: energy-forecasting-api
  namespace: energy-forecasting
spec:
  selector:
    app: energy-forecasting-api
  ports:
  - port: 80
    targetPort: 8000
  type: ClusterIP
```

#### Ingress
```yaml
# k8s/production/api-ingress.yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: energy-forecasting-api
  namespace: energy-forecasting
  annotations:
    cert-manager.io/cluster-issuer: letsencrypt-prod
    nginx.ingress.kubernetes.io/rate-limit: "100"
spec:
  tls:
  - hosts:
    - api.energy-forecasting.com
    secretName: energy-forecasting-tls
  rules:
  - host: api.energy-forecasting.com
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: energy-forecasting-api
            port:
              number: 80
```

## GPU Training Deployment

```yaml
# k8s/training/trainer-job.yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: energy-forecasting-trainer
  namespace: energy-forecasting
spec:
  template:
    spec:
      containers:
      - name: trainer
        image: your-registry/energy-forecasting-trainer:v1.0.0
        command: ["python", "scripts/train.py"]
        args: ["--config", "configs/base.yaml", "--ensemble"]
        resources:
          limits:
            nvidia.com/gpu: 1
            memory: "16Gi"
            cpu: "8"
          requests:
            nvidia.com/gpu: 1
            memory: "8Gi"
            cpu: "4"
      restartPolicy: OnFailure
  backoffLimit: 3
```

## Monitoring Stack Deployment

```bash
# Deploy Prometheus Operator
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm install prometheus prometheus-community/kube-prometheus-stack \
  --namespace monitoring \
  --set prometheus.prometheusSpec.retention=30d \
  --set prometheus.prometheusSpec.storageSpec.volumeClaimTemplate.spec.resources.requests.storage=50Gi

# Deploy Grafana Dashboards
kubectl apply -f k8s/monitoring/grafana-dashboards.yaml
```

## CI/CD Pipeline

### GitHub Actions
The repository includes three workflows:
1. **CI** (`.github/workflows/ci.yml`): Lint, test, security scan, Docker build
2. **CD** (`.github/workflows/cd.yml`): Deploy to staging/production with blue-green
3. **Retrain** (`.github/workflows/retrain.yml`): Weekly automated retraining

### Required Secrets
```bash
# GitHub Repository Settings > Secrets
DOCKERHUB_USERNAME
DOCKERHUB_TOKEN
KUBECONFIG_STAGING      # base64 encoded
KUBECONFIG_PRODUCTION   # base64 encoded
SLACK_WEBHOOK_URL
PAGERDUTY_KEY
GRAFANA_PASSWORD
```

## Environment Configuration

### Required Environment Variables
```bash
# .env file
CONFIG_PATH=configs/base.yaml
MODEL_REGISTRY=models/registry
SERVING_HOST=0.0.0.0
SERVING_PORT=8000
SERVING_WORKERS=4
MLFLOW_TRACKING_URI=http://mlflow:5000
GRAFANA_PASSWORD=secure-password
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/XXX
SMTP_HOST=smtp.gmail.com
SMTP_USER=alerts@yourcompany.com
SMTP_PASS=app-specific-password
```

## Database (MLflow)

```yaml
# For production, use PostgreSQL
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: mlflow-pvc
  namespace: energy-forecasting
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 20Gi
```

## SSL/TLS Configuration

### Cert-Manager
```bash
kubectl apply -f https://github.com/cert-manager/cert-manager/releases/download/v1.13.0/cert-manager.yaml

# Create ClusterIssuer
kubectl apply -f - <<EOF
apiVersion: cert-manager.io/v1
kind: ClusterIssuer
metadata:
  name: letsencrypt-prod
spec:
  acme:
    server: https://acme-v02.api.letsencrypt.org/directory
    email: admin@yourcompany.com
    privateKeySecretRef:
      name: letsencrypt-prod
    solvers:
    - http01:
        ingress:
          class: nginx
EOF
```

## Scaling

### Horizontal Pod Autoscaler
```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: energy-forecasting-api-hpa
  namespace: energy-forecasting
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: energy-forecasting-api
  minReplicas: 3
  maxReplicas: 20
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
```

## Backup & Disaster Recovery

### Model Registry Backup
```bash
# Backup models to S3/GCS
aws s3 sync models/registry s3://your-bucket/energy-forecasting/models/

# Automated daily backup via CronJob
kubectl apply -f - <<EOF
apiVersion: batch/v1
kind: CronJob
metadata:
  name: model-backup
  namespace: energy-forecasting
spec:
  schedule: "0 3 * * *"
  jobTemplate:
    spec:
      template:
        spec:
          containers:
          - name: backup
            image: amazon/aws-cli
            command: ["aws", "s3", "sync", "/models", "s3://bucket/models"]
            volumeMounts:
            - name: models
              mountPath: /models
          volumes:
          - name: models
            persistentVolumeClaim:
              claimName: models-pvc
          restartPolicy: OnFailure
EOF
```

## Health Checks

```bash
# API health
curl -f http://localhost:8000/health

# Model status
curl http://localhost:8000/models

# Metrics
curl http://localhost:8000/metrics
```

## Troubleshooting

### Common Issues

1. **Model not loading**
   - Check model path in `MODEL_REGISTRY`
   - Verify model file exists and is valid joblib

2. **High latency**
   - Check CPU/memory limits
   - Enable caching in serving config
   - Consider model quantization

3. **OOM errors**
   - Increase memory limits
   - Reduce batch size
   - Use gradient accumulation

4. **GPU not detected**
   - Install NVIDIA device plugin
   - Verify `nvidia-smi` in container

### Debug Commands
```bash
# View pod logs
kubectl logs -n energy-forecasting -l app=energy-forecasting-api --tail=100 -f

# Exec into pod
kubectl exec -it -n energy-forecasting deployment/energy-forecasting-api -- bash

# Check resource usage
kubectl top pods -n energy-forecasting

# Check events
kubectl get events -n energy-forecasting --sort-by=.metadata.creationTimestamp
```

## Rollback Procedure

```bash
# Quick rollback (Kubernetes)
kubectl rollout undo deployment/energy-forecasting-api -n energy-forecasting

# Rollback to specific revision
kubectl rollout undo deployment/energy-forecasting-api -n energy-forecasting --to-revision=3

# Verify rollback
kubectl rollout status deployment/energy-forecasting-api -n energy-forecasting
```

## Security Checklist

- [ ] All secrets in Kubernetes Secrets (not ConfigMaps)
- [ ] Network policies restrict inter-pod communication
- [ ] Pod Security Standards enforced
- [ ] Images scanned for vulnerabilities
- [ ] RBAC least privilege
- [ ] Audit logging enabled
- [ ] TLS 1.2+ everywhere
- [ ] Rate limiting on API
- [ ] Input validation on all endpoints