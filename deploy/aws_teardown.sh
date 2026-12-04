#!/usr/bin/env bash
# =====================================================================
# MediBot v2 — AWS TEARDOWN: deletes everything deploy/aws_setup.sh created.
# Run in AWS CloudShell. This permanently deletes the server, its
# database and the S3 knowledge-base backup. (Your Pinecone index is not touched.)
#
#   bash aws_teardown.sh            (REGION defaults to eu-north-1)
# =====================================================================
set -euo pipefail

REGION="${REGION:-eu-north-1}"
PROJECT="medibot"
export AWS_DEFAULT_REGION="$REGION"
export AWS_REGION="$REGION"   # CloudShell sets AWS_REGION, which would override AWS_DEFAULT_REGION
export AWS_PAGER=""

ok()   { printf '    \033[32m✓\033[0m %s\n' "$*"; }
skip() { printf '    - %s\n' "$*"; }

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
DOCS_BUCKET="${PROJECT}-data-${ACCOUNT_ID}"
ROLE_NAME="${PROJECT}-ec2-role"
PROFILE_NAME="${PROJECT}-ec2-profile"
SG_NAME="${PROJECT}-web-sg"
INSTANCE_NAME="${PROJECT}-server"
EIP_NAME="${PROJECT}-ip"

cat <<EOF

This PERMANENTLY deletes, in account ${ACCOUNT_ID} / ${REGION}:
  - EC2 instance ${INSTANCE_NAME} and its disk (database, dashboards)
  - Elastic IP ${EIP_NAME}
  - Security group ${SG_NAME}
  - IAM role ${ROLE_NAME} and instance profile ${PROFILE_NAME}
  - S3 bucket ${DOCS_BUCKET} with ALL its files (knowledge-base backup)
EOF
read -r -p "Type 'delete' to continue: " answer
[ "$answer" = "delete" ] || { echo "Cancelled."; exit 0; }

# EC2 instance
IDS="$(aws ec2 describe-instances \
  --filters Name=tag:Name,Values="$INSTANCE_NAME" Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[].Instances[].InstanceId' --output text)"
if [ -n "$IDS" ]; then
  # shellcheck disable=SC2086
  aws ec2 terminate-instances --instance-ids $IDS >/dev/null
  echo "    terminating $IDS (takes a minute)..."
  # shellcheck disable=SC2086
  aws ec2 wait instance-terminated --instance-ids $IDS
  ok "instance terminated"
else skip "no instance"; fi

# Elastic IP
for alloc in $(aws ec2 describe-addresses --filters Name=tag:Name,Values="$EIP_NAME" \
                 --query 'Addresses[].AllocationId' --output text); do
  aws ec2 release-address --allocation-id "$alloc"
  ok "released Elastic IP $alloc"
done

# Security group
SG_ID="$(aws ec2 describe-security-groups --filters Name=group-name,Values="$SG_NAME" \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || echo None)"
if [ "$SG_ID" != "None" ] && [ -n "$SG_ID" ]; then
  for _ in 1 2 3 4 5 6; do
    aws ec2 delete-security-group --group-id "$SG_ID" 2>/dev/null && { ok "deleted security group"; break; }
    sleep 10
  done
else skip "no security group"; fi

# IAM
if aws iam get-instance-profile --instance-profile-name "$PROFILE_NAME" >/dev/null 2>&1; then
  aws iam remove-role-from-instance-profile --instance-profile-name "$PROFILE_NAME" --role-name "$ROLE_NAME" 2>/dev/null || true
  aws iam delete-instance-profile --instance-profile-name "$PROFILE_NAME"
  ok "deleted instance profile"
fi
if aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam detach-role-policy --role-name "$ROLE_NAME" \
    --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore 2>/dev/null || true
  aws iam delete-role-policy --role-name "$ROLE_NAME" --policy-name "${PROJECT}-s3-access" 2>/dev/null || true
  aws iam delete-role --role-name "$ROLE_NAME"
  ok "deleted IAM role"
fi

# S3 bucket (empty first)
if aws s3api head-bucket --bucket "$DOCS_BUCKET" 2>/dev/null; then
  aws s3 rb "s3://$DOCS_BUCKET" --force >/dev/null
  ok "deleted bucket $DOCS_BUCKET"
else skip "no bucket $DOCS_BUCKET"; fi

echo
echo "Done. Nothing from this project is left running in ${REGION}."
