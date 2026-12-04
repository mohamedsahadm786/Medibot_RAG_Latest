#!/usr/bin/env bash
# =====================================================================
# MediBot v2 — AWS SETUP. Run this in AWS CloudShell.
#
# Creates, in one region (default eu-north-1 / Stockholm):
#   - S3 bucket for a private backup of the knowledge-base files (PDF, DB dump, BM25)
#   - IAM role for the server (that S3 bucket + Session Manager), no access keys
#   - Security group: web port 80 public; SSH only via EC2 Instance Connect
#   - Elastic IP (fixed public address)
#   - EC2 instance: m7i-flex.large (2 vCPU, 8 GB, free-plan eligible),
#     Amazon Linux 2023, 30 GB gp3, 4 GB swap; installs Docker and clones
#     this repo on first boot
#
# Accounts made with AWS's "projects" sign-up are locked to one home
# Region (UAE -> eu-north-1). Pass REGION=... if yours is different.
#
# Safe to re-run: anything that already exists is reused.
#
# Usage:
#   bash aws_setup.sh
#   REGION=eu-north-1 INSTANCE_TYPE=m7i-flex.large bash aws_setup.sh
# =====================================================================
set -euo pipefail

REGION="${REGION:-eu-north-1}"
INSTANCE_TYPE="${INSTANCE_TYPE:-m7i-flex.large}"
DISK_GB="${DISK_GB:-30}"
REPO_URL="${REPO_URL:-https://github.com/mohamedsahadm786/Medibot_RAG_Latest.git}"
REPO_BRANCH="${REPO_BRANCH:-aws-redeploy}"
PROJECT="medibot"

export AWS_DEFAULT_REGION="$REGION"
export AWS_REGION="$REGION"   # CloudShell sets AWS_REGION, which would override AWS_DEFAULT_REGION
export AWS_PAGER=""

say()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '    \033[33m!\033[0m %s\n' "$*"; }
die()  { printf '\n\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

command -v aws >/dev/null || die "AWS CLI not found. Run this in AWS CloudShell."

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)" \
  || die "Could not read your AWS identity. Are you signed in?"

DOCS_BUCKET="${PROJECT}-data-${ACCOUNT_ID}"
ROLE_NAME="${PROJECT}-ec2-role"
PROFILE_NAME="${PROJECT}-ec2-profile"
SG_NAME="${PROJECT}-web-sg"
INSTANCE_NAME="${PROJECT}-server"
EIP_NAME="${PROJECT}-ip"
APP_DIR="/opt/medibot"

cat <<EOF

This will create the following in account ${ACCOUNT_ID}, region ${REGION}:
  S3 bucket       : ${DOCS_BUCKET}  (private: knowledge-base backup)
  IAM role        : ${ROLE_NAME}
  Security group  : ${SG_NAME}  (port 80 public, SSH via EC2 Instance Connect only)
  Elastic IP      : ${EIP_NAME}
  EC2 instance    : ${INSTANCE_NAME}  (${INSTANCE_TYPE}, ${DISK_GB} GB gp3, Amazon Linux 2023)
  Repo            : ${REPO_URL} (branch ${REPO_BRANCH})

The EC2 instance uses your AWS free-plan credits while it runs
(m7i-flex.large is roughly \$0.10/hour; stop it when you're not demoing).
EOF
read -r -p "Continue? (y/N) " answer
[[ "$answer" =~ ^[Yy]$ ]] || { echo "Cancelled."; exit 0; }

# ---------------------------------------------------------------------
say "1/6  S3 bucket (private)"
# ---------------------------------------------------------------------
if aws s3api head-bucket --bucket "$DOCS_BUCKET" 2>/dev/null; then
  ok "$DOCS_BUCKET already exists"
else
  if [ "$REGION" = "us-east-1" ]; then
    aws s3api create-bucket --bucket "$DOCS_BUCKET" >/dev/null
  else
    aws s3api create-bucket --bucket "$DOCS_BUCKET" \
      --create-bucket-configuration "LocationConstraint=${REGION}" >/dev/null
  fi
  ok "created $DOCS_BUCKET"
fi
aws s3api put-public-access-block --bucket "$DOCS_BUCKET" \
  --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
ok "public access blocked"

# ---------------------------------------------------------------------
say "2/6  IAM role for the server"
# ---------------------------------------------------------------------
if aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  ok "role $ROLE_NAME already exists"
else
  aws iam create-role --role-name "$ROLE_NAME" \
    --description "MediBot server: S3 bucket + Session Manager" \
    --assume-role-policy-document '{
      "Version": "2012-10-17",
      "Statement": [{"Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"}, "Action": "sts:AssumeRole"}]
    }' >/dev/null
  ok "created role $ROLE_NAME"
fi

aws iam attach-role-policy --role-name "$ROLE_NAME" \
  --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam put-role-policy --role-name "$ROLE_NAME" --policy-name "${PROJECT}-s3-access" \
  --policy-document "{
  \"Version\": \"2012-10-17\",
  \"Statement\": [
    {
      \"Sid\": \"Objects\",
      \"Effect\": \"Allow\",
      \"Action\": [\"s3:GetObject\", \"s3:PutObject\", \"s3:DeleteObject\"],
      \"Resource\": \"arn:aws:s3:::${DOCS_BUCKET}/*\"
    },
    {
      \"Sid\": \"Bucket\",
      \"Effect\": \"Allow\",
      \"Action\": [\"s3:ListBucket\", \"s3:GetBucketLocation\"],
      \"Resource\": \"arn:aws:s3:::${DOCS_BUCKET}\"
    }
  ]
}"
ok "S3 + Session Manager permissions attached"

if aws iam get-instance-profile --instance-profile-name "$PROFILE_NAME" >/dev/null 2>&1; then
  ok "instance profile $PROFILE_NAME already exists"
else
  aws iam create-instance-profile --instance-profile-name "$PROFILE_NAME" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$PROFILE_NAME" --role-name "$ROLE_NAME"
  ok "created instance profile $PROFILE_NAME"
  echo "    waiting 15s for IAM to propagate..."
  sleep 15
fi

# ---------------------------------------------------------------------
say "3/6  Security group"
# ---------------------------------------------------------------------
VPC_ID="$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)"
[ "$VPC_ID" != "None" ] && [ -n "$VPC_ID" ] || die "No default VPC in $REGION. Create one: VPC console -> Actions -> Create default VPC."

SG_ID="$(aws ec2 describe-security-groups \
  --filters Name=group-name,Values="$SG_NAME" Name=vpc-id,Values="$VPC_ID" \
  --query 'SecurityGroups[0].GroupId' --output text)"
if [ "$SG_ID" = "None" ] || [ -z "$SG_ID" ]; then
  SG_ID="$(aws ec2 create-security-group --group-name "$SG_NAME" --vpc-id "$VPC_ID" \
    --description "MediBot: web on 80, SSH via EC2 Instance Connect" \
    --query GroupId --output text)"
  ok "created $SG_NAME ($SG_ID)"
else
  ok "$SG_NAME already exists ($SG_ID)"
fi

add_ingress() {
  # Ignore "already exists" errors so re-runs are clean
  aws ec2 authorize-security-group-ingress --group-id "$SG_ID" --ip-permissions "$1" >/dev/null 2>&1 || true
}
add_ingress '[{"IpProtocol":"tcp","FromPort":80,"ToPort":80,"IpRanges":[{"CidrIp":"0.0.0.0/0","Description":"Website + API (nginx)"}]}]'
ok "port 80 open to the internet (website, API and Grafana behind nginx)"

EIC_PL="$(aws ec2 describe-managed-prefix-lists \
  --filters Name=prefix-list-name,Values="com.amazonaws.${REGION}.ec2-instance-connect" \
  --query 'PrefixLists[0].PrefixListId' --output text 2>/dev/null || echo None)"
if [ "$EIC_PL" != "None" ] && [ -n "$EIC_PL" ]; then
  add_ingress "[{\"IpProtocol\":\"tcp\",\"FromPort\":22,\"ToPort\":22,\"PrefixListIds\":[{\"PrefixListId\":\"${EIC_PL}\",\"Description\":\"EC2 Instance Connect\"}]}]"
  ok "SSH allowed only from EC2 Instance Connect (browser terminal)"
else
  warn "EC2 Instance Connect prefix list not found; use Session Manager to connect instead"
fi

# ---------------------------------------------------------------------
say "4/6  Elastic IP (fixed public address)"
# ---------------------------------------------------------------------
EIP_ALLOC="$(aws ec2 describe-addresses --filters Name=tag:Name,Values="$EIP_NAME" \
  --query 'Addresses[0].AllocationId' --output text)"
if [ "$EIP_ALLOC" = "None" ] || [ -z "$EIP_ALLOC" ]; then
  EIP_ALLOC="$(aws ec2 allocate-address --domain vpc \
    --tag-specifications "ResourceType=elastic-ip,Tags=[{Key=Name,Value=${EIP_NAME}},{Key=Project,Value=${PROJECT}}]" \
    --query AllocationId --output text)"
  ok "allocated Elastic IP"
else
  ok "Elastic IP already allocated"
fi
PUBLIC_IP="$(aws ec2 describe-addresses --allocation-ids "$EIP_ALLOC" --query 'Addresses[0].PublicIp' --output text)"
ok "site will be at: http://${PUBLIC_IP}"

# ---------------------------------------------------------------------
say "5/6  EC2 instance"
# ---------------------------------------------------------------------
INSTANCE_ID="$(aws ec2 describe-instances \
  --filters Name=tag:Name,Values="$INSTANCE_NAME" Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[0].Instances[0].InstanceId' --output text)"

if [ "$INSTANCE_ID" != "None" ] && [ -n "$INSTANCE_ID" ]; then
  ok "instance already exists ($INSTANCE_ID) — not creating another"
  STATE="$(aws ec2 describe-instances --instance-ids "$INSTANCE_ID" --query 'Reservations[0].Instances[0].State.Name' --output text)"
  if [ "$STATE" = "stopped" ]; then
    aws ec2 start-instances --instance-ids "$INSTANCE_ID" >/dev/null
    ok "started it (it was stopped)"
  fi
else
  AMI_ID="$(aws ssm get-parameter \
    --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
    --query Parameter.Value --output text)"
  ok "Amazon Linux 2023 AMI: $AMI_ID"

  USER_DATA_FILE="$(mktemp)"
  cat > "$USER_DATA_FILE" <<USERDATA
#!/bin/bash
# First-boot setup: swap, Docker, Compose, Buildx, git, and this repo.
set -euxo pipefail
exec > /var/log/medibot-bootstrap.log 2>&1

# 4 GB swap: headroom for the ML models on an 8 GB machine
if [ ! -f /swapfile ]; then
  fallocate -l 4G /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=4096
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  echo '/swapfile swap swap defaults 0 0' >> /etc/fstab
fi
sysctl -w vm.swappiness=10
echo 'vm.swappiness=10' > /etc/sysctl.d/99-medibot.conf

dnf install -y docker git
systemctl enable --now docker
usermod -aG docker ec2-user

mkdir -p /usr/local/lib/docker/cli-plugins
curl -fsSL "https://github.com/docker/compose/releases/download/v2.39.4/docker-compose-linux-x86_64" \
  -o /usr/local/lib/docker/cli-plugins/docker-compose
curl -fsSL "https://github.com/docker/buildx/releases/download/v0.29.1/buildx-v0.29.1.linux-amd64" \
  -o /usr/local/lib/docker/cli-plugins/docker-buildx || true
chmod +x /usr/local/lib/docker/cli-plugins/*

APP_DIR=${APP_DIR}
if [ ! -d "\$APP_DIR/.git" ]; then
  git clone --branch "${REPO_BRANCH}" "${REPO_URL}" "\$APP_DIR"
fi
cat > "\$APP_DIR/deploy/aws.env" <<AWSENV
REGION=${REGION}
DOCS_BUCKET=${DOCS_BUCKET}
PUBLIC_IP=${PUBLIC_IP}
AWSENV
chown -R ec2-user:ec2-user "\$APP_DIR"
git config --system --add safe.directory "\$APP_DIR"
touch /var/log/medibot-bootstrap.done
USERDATA

  # Retry a few times: a brand-new instance profile can take a moment to be usable
  for attempt in 1 2 3 4 5; do
    if INSTANCE_ID="$(aws ec2 run-instances \
        --image-id "$AMI_ID" \
        --instance-type "$INSTANCE_TYPE" \
        --iam-instance-profile Name="$PROFILE_NAME" \
        --security-group-ids "$SG_ID" \
        --block-device-mappings "DeviceName=/dev/xvda,Ebs={VolumeSize=${DISK_GB},VolumeType=gp3,DeleteOnTermination=true}" \
        --metadata-options "HttpTokens=required,HttpEndpoint=enabled,HttpPutResponseHopLimit=2" \
        --user-data "file://${USER_DATA_FILE}" \
        --tag-specifications \
          "ResourceType=instance,Tags=[{Key=Name,Value=${INSTANCE_NAME}},{Key=Project,Value=${PROJECT}}]" \
          "ResourceType=volume,Tags=[{Key=Name,Value=${INSTANCE_NAME}},{Key=Project,Value=${PROJECT}}]" \
        --query 'Instances[0].InstanceId' --output text 2>/tmp/run-instances.err)"; then
      break
    fi
    if grep -q "iamInstanceProfile\|Invalid IAM Instance Profile" /tmp/run-instances.err && [ "$attempt" -lt 5 ]; then
      echo "    IAM profile not ready yet, retrying in 10s..."
      sleep 10
    else
      cat /tmp/run-instances.err >&2
      die "Could not launch the instance (see the error above)."
    fi
  done
  rm -f "$USER_DATA_FILE"
  ok "launched $INSTANCE_ID"
fi

echo "    waiting for the instance to be running..."
aws ec2 wait instance-running --instance-ids "$INSTANCE_ID"
ok "instance is running"

# ---------------------------------------------------------------------
say "6/6  Attach the Elastic IP"
# ---------------------------------------------------------------------
aws ec2 associate-address --allocation-id "$EIP_ALLOC" --instance-id "$INSTANCE_ID" >/dev/null
ok "$PUBLIC_IP -> $INSTANCE_ID"

cat <<EOF

=====================================================================
 AWS setup done.
=====================================================================
 Instance   : $INSTANCE_ID  ($INSTANCE_TYPE, region $REGION)
 Site (soon): http://$PUBLIC_IP
 S3 bucket  : $DOCS_BUCKET

 NEXT (wait ~3 minutes for first-boot setup to finish):
 1. EC2 console -> Instances -> $INSTANCE_NAME -> Connect
    -> "EC2 Instance Connect" tab -> Connect   (or the "Session Manager" tab)
 2. In that terminal run:
      sudo bash ${APP_DIR}/deploy/server_deploy.sh
=====================================================================
EOF
