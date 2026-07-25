#!/bin/bash

TRAINING_JOB_NAME=$1
aws ssm start-session \
    --target sagemaker-training-job:${TRAINING_JOB_NAME} \
    --region us-east-1 \
    --document-name AWS-StartPortForwardingSession \
    --parameters '{"portNumber":["6006"],"localPortNumber":["9999"]}'