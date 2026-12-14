# Lab 4 – Model Deploy
**Persona:** ML Engineer
Integrate with CI/CD tools to automate model build and deployment onto **Amazon SageMaker AI (SMAI)** endpoints, then validate the deployed endpoint.
## What you'll do
- **Lab 4A – ML CI/CD:** wire up GitHub Actions to automate build → register → deploy for the bank-marketing classifier, and deploy an approved model from the **SMAI** Model Registry to a real-time endpoint (`lab-4a-bootstrap.ipynb` does the setup).
- **Lab 4B – ML endpoint testing:** validate the endpoint Lab 4A deployed (`lab-4b-endpoint-testing.ipynb`).
- **Lab 4C – GenAI CI/CD:** apply the same flow to the fine-tuned Llama model, using the `../seed-code/llm-fine-tuning/` repos (`lab-4c-bootstrap.ipynb` does the setup).
## Contents
- `lab-4a-bootstrap.ipynb` – Lab 4A setup. Runs preflight checks, then creates the GitHub repositories, the GitHub OIDC role stack, the CodeConnection and the SageMaker project, and starts and watches the build and deploy. It stops where you must act: the CodeConnections handshake, GitHub sign-in and model approval. Safe to re-run.
- `lab-4c-bootstrap.ipynb` – Lab 4C setup. The same flow for the GenAI fine-tuning project. Run it after Lab 4A: it reuses that lab's GitHub organization and CodeConnection.
- `lab4a_setup.py` – the helper module both bootstrap notebooks import. Keep it in the same folder as the notebooks. It uses the `gh` CLI when it can install it and falls back to the GitHub REST API.
- `lab-4b-endpoint-testing.ipynb` – Lab 4B. Acceptance test for the Lab 4A CI/CD deploy. Finds the `<ModelName>-model-group-endpoint` endpoint, traces it to its Approved Model Registry version, and tests it with JSON, CSV, evaluation-set, and malformed requests.
## Related assets
- `../seed-code/classification/` – MLOps seed repositories for model build and model deploy, including the event-driven automation blueprint. See `../seed-code/classification/model_build/README.md` for full setup.
- `../seed-code/llm-fine-tuning/` – Seed repositories for the Lab 4C GenAI flow.
> **Mono-repo note**: the build and deploy repos are shared across every model
> created from this project template — each one lands in its own
> `models/<model-name>/` folder rather than a fresh pair of repos. See the
> "Mono-repo layout" section in `../seed-code/classification/model_build/README.md`.
