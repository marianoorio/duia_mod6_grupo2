.PHONY: help setup data data-zip data-unzip train index demo eval eval-online app test clean docker-build docker-up docker-down docker-test

.DEFAULT_GOAL := help

UV := uv

help: ## Muestra este menú de ayuda en español
	@echo ""
	@echo "Preconsulta Neumonía — Comandos disponibles (DUIA Módulo 6 · Grupo 2)"
	@echo "---------------------------------------------------------------------"
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  make %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo ""

setup: ## Instala dependencias con uv (Python 3.12)
	$(UV) sync --python 3.12

data: ## Genera datos crudos versionados en data/raw/raw-ddmmyyyyhhmmss/
	$(UV) run python data/generate_data.py generate

data-zip: ## Comprime la última carpeta data/raw/raw-* en un .zip versionado
	$(UV) run python data/generate_data.py zip

data-unzip: ## Descomprime el último archivo data/raw/raw-*.zip
	$(UV) run python data/generate_data.py unzip

train: ## Entrena el modelo ML, calibra umbral y calcula SHAP, árbol sustituto y fairness
	$(UV) run python models/train_model.py

index: ## Construye el índice vectorial ChromaDB con las notas clínicas simuladas
	$(UV) run python -m preconsulta.rag_service

demo: ## Ejecuta una demo rápida del flujo LangGraph en terminal (modo offline)
	$(UV) run python -m preconsulta.graph --offline

eval: ## Ejecuta la evaluación del benchmark de 6 casos en modo offline
	$(UV) run python -m preconsulta.evaluator --offline

eval-online: ## Ejecuta la evaluación completa con Groq LLM + LLM-as-a-judge
	$(UV) run python -m preconsulta.evaluator

app: ## Inicia la interfaz web interactiva en Streamlit (http://localhost:8501)
	$(UV) run streamlit run app/streamlit_app.py

test: ## Ejecuta la suite de pruebas automatizadas (pytest)
	$(UV) run pytest -v

clean: ## Limpia archivos temporales de Python y caché de pytest
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache

docker-build: ## Construye la imagen Docker de la aplicación
	docker build -t preconsulta-neumonia .

docker-up: ## Levanta la aplicación en Docker (http://localhost:8501)
	docker compose up --build

docker-down: ## Detiene los contenedores Docker
	docker compose down

docker-test: ## Ejecuta la suite pytest dentro del contenedor Docker
	docker compose run --rm app pytest -v
