# AWS Serverless Image Processing Pipeline

A serverless image processing application built on AWS that automatically resizes images, runs AI-powered analysis using Amazon Rekognition, and stores structured metadata in DynamoDB. Supports batch processing via zip archives and scheduled workflows through EventBridge.

## Architecture

```
S3 Upload → Lambda → Pillow (resize) → Rekognition (analyze) → DynamoDB (metadata)
                                                              → S3 (processed images)
```

**AWS Services Used:**
- **Lambda** — Core processing controller
- **S3** — Source and processed image storage
- **Rekognition** — Label detection, facial analysis, and text extraction
- **DynamoDB** — Structured metadata storage
- **EventBridge** — Scheduled batch processing triggers

## Features

- **Automatic Image Resizing** — Configurable target dimensions using Pillow
- **AI-Powered Analysis** — Three Rekognition modes:
  - `labels` — Object and scene detection
  - `faces` — Facial attribute analysis
  - `text` — OCR text extraction
- **Batch Processing** — Upload zip archives for bulk image processing
- **Configurable Pipeline** — All parameters driven by environment variables
- **Metadata Storage** — Full analysis results persisted to DynamoDB with timestamps

## Configuration

| Variable | Description | Default |
|----------|-------------|---------|
| `SOURCE_BUCKET` | S3 bucket for uploads | — |
| `PROCESSED_BUCKET` | S3 bucket for processed images | — |
| `DYNAMO_TABLE` | DynamoDB table for metadata | — |
| `REKOGNITION_MODE` | Analysis type: `labels`, `faces`, `text` | `labels` |
| `TARGET_SIZE` | Resize dimensions | `800x600` |
| `MIN_CONFIDENCE` | Minimum confidence threshold (%) | `80` |
| `MAX_LABELS` | Maximum labels to return | `10` |

## Deployment

### Prerequisites
- AWS CLI configured with appropriate IAM permissions
- Python 3.9+

### Setup

1. Create the required AWS resources (S3 buckets, DynamoDB table, Lambda function)
2. Package and deploy:

```bash
pip install pillow boto3 -t package/
cd package && zip -r ../deployment.zip .
cd .. && zip deployment.zip lambda_core_controller.py
aws lambda update-function-code --function-name your-function --zip-file fileb://deployment.zip
```

3. Configure environment variables on the Lambda function
4. Set up S3 event notifications or EventBridge rules to trigger the Lambda

## Tech Stack

- Python 3.9
- boto3 (AWS SDK)
- Pillow (image processing)
- Amazon Rekognition
- Amazon DynamoDB
- Amazon S3
- AWS Lambda

## License

MIT
