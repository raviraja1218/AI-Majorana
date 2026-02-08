# Deployment configuration for dashboard
DEPLOYMENT_CONFIG = {
    "local": {"port": 8501, "host": "localhost"},
    "docker": {"image_name": "majorana-dashboard"},
    "cloud": {"provider": "aws", "instance_type": "t3.medium"}
}
