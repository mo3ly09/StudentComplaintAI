# StudentComplaintAI

## Final Year Project

**Title:** An AI-Based System for Automated Classification and Prioritisation of Student Complaints

**Student:** Mohammed Aly

**Module:** 6500CSQR - Final Year Project

**Supervisor:** Dr. Hafeez Ur Rehman

**Institution:** Oryx University in partnership with Liverpool John Moores University

**Academic Year:** 2026-2027

## Project Overview

This project investigates the application of natural language processing and machine learning to automate the classification, prioritisation and departmental routing of university student complaints and requests.

The proposed system will integrate trained machine learning models into a web application that allows students to submit complaints and enables university staff to monitor, manage and resolve them.

## Project Objectives

- Prepare and analyse labelled university complaint data.
- Investigate and compare BERT, DistilBERT and ALBERT.
- Evaluate classification accuracy and computational efficiency.
- Investigate model optimisation and compression techniques.
- Implement a separate complaint urgency assessment mechanism.
- Automate departmental routing.
- Develop a student submission interface and staff dashboard.
- Evaluate the performance and functionality of the integrated system.

## Target Complaint Categories

1. Academic
2. Assessment
3. Registration
4. Fees
5. Facilities
6. IT
7. Library
8. Student Services

## Approved Primary Dataset

University Students Complaints Dataset - Md. Al Amin (2026).

Source:
https://huggingface.co/datasets/alaminxpro/university-students-complaints

Licence: CC BY 4.0.

The initial experiments will use the primary dataset only, following supervisor guidance. The original dataset contains five broad complaint categories. Further category mapping and supplementary data experiments will be considered following the initial evaluation.

## Model Comparison

The project will investigate three pretrained transformer architectures:

- BERT
- DistilBERT
- ALBERT

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Number of model parameters
- Model size
- Inference time
- Confusion matrix

## Development Environment

- Python 3.11.9
- PyTorch
- Hugging Face Transformers
- NVIDIA GeForce RTX 5060
- Visual Studio Code
- Git and GitHub

## Ethical Considerations

The project uses secondary university complaint data. Unnecessary demographic information will be excluded from model inputs. Data will be screened for identifiable or sensitive information before processing.

The prototype is intended to be evaluated without recruiting human participants or collecting new personal student information.

Data processing and model training remain subject to confirmation of the applicable ethical approval requirements.

## Current Project Status

- Project proposal approved.
- Project specification approved.
- Primary dataset selected with supervisor guidance.
- Development environment established.
- Data preparation and model training pending.

## Development Documentation

Project progress, experimental configurations, evaluation results and technical decisions will be documented throughout the development lifecycle.