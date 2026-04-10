from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from datasets import Dataset
from langchain_core.documents import Document
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

from app.chains.rag_langchain import LangChainRAG
from app.core.logging import logger
from app.llm.llm_client import get_llm
from app.vectorstore.vectordb import get_embedding_model


DEFAULT_METRICS = [
    faithfulness,
    context_recall,
    answer_relevancy,
    context_precision,
]


def load_evaluation_samples(file_path: str | Path) -> list[dict[str, Any]]:
    """
    Load evaluation samples from JSON or CSV.

    Expected fields per sample:
    - question
    - ground_truth
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Evaluation file not found: {path}")

    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("samples", [])
    elif path.suffix.lower() == ".csv":
        data = pd.read_csv(path).to_dict(orient="records")
    else:
        raise ValueError("Only .json and .csv evaluation files are supported.")

    if not isinstance(data, list):
        raise ValueError("Evaluation data must be a list of samples.")

    return data


def build_evaluation_dataset(rows: list[dict[str, Any]]) -> Dataset:
    """
    Convert prepared rows into the schema expected by RAGAS.
    """
    normalized_rows: list[dict[str, Any]] = []

    for row in rows:
        user_input = row.get("user_input") or row.get("question")
        response = row.get("response") or row.get("answer")
        reference = row.get("reference") or row.get("ground_truth")
        contexts = row.get("retrieved_contexts") or row.get("contexts") or []

        if not user_input or response is None or reference is None:
            raise ValueError(
                "Each evaluation row must include user_input/question, response/answer, and reference/ground_truth."
            )

        if isinstance(contexts, str):
            contexts = [contexts]

        normalized_rows.append(
            {
                "user_input": user_input,
                "response": response,
                "retrieved_contexts": list(contexts),
                "reference": reference,
            }
        )

    return Dataset.from_list(normalized_rows)


class RAGEvaluator:
    """
    Offline RAG evaluation pipeline using RAGAS.
    """

    def __init__(self, rag_pipeline=None):
        self.rag_pipeline = rag_pipeline or LangChainRAG()
        self._llm_wrapper = None
        self._embedding_wrapper = None

    def prepare_samples(self, samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Run the current RAG pipeline on evaluation questions and prepare a RAGAS dataset.
        """
        prepared_rows: list[dict[str, Any]] = []

        for sample in samples:
            question = sample.get("question") or sample.get("user_input")
            ground_truth = sample.get("ground_truth") or sample.get("reference")

            if not question or ground_truth is None:
                raise ValueError("Each sample must include 'question' and 'ground_truth' (or 'reference').")

            if sample.get("response") and (sample.get("retrieved_contexts") or sample.get("contexts")):
                answer = sample.get("response") or sample.get("answer", "")
                contexts = sample.get("retrieved_contexts") or sample.get("contexts") or []
            else:
                logger.info("Generating RAG answer for evaluation question: {}", question)
                result = self.rag_pipeline.run(question)
                answer = result.get("answer", "")
                contexts = self._extract_contexts(result.get("sources", []))

            prepared_rows.append(
                {
                    "user_input": question,
                    "response": answer,
                    "retrieved_contexts": contexts,
                    "reference": ground_truth,
                }
            )

        return prepared_rows

    def evaluate_samples(self, samples: list[dict[str, Any]], save_path: str | Path | None = None) -> dict[str, Any]:
        """
        Evaluate prepared samples with RAGAS metrics.
        """
        prepared_rows = self.prepare_samples(samples)
        dataset = build_evaluation_dataset(prepared_rows)

        logger.info("Running RAGAS evaluation on {} samples...", len(prepared_rows))

        result = evaluate(
            dataset=dataset,
            metrics=DEFAULT_METRICS,
            llm=self._get_llm_wrapper(),
            embeddings=self._get_embedding_wrapper(),
            show_progress=True,
            raise_exceptions=False,
        )

        results_df = result.to_pandas()
        summary = self._summarize_results(results_df)

        if save_path:
            output_path = Path(save_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            results_df.to_csv(output_path, index=False)
            logger.info("Saved RAGAS evaluation results to {}", output_path)

        logger.info("RAGAS summary: {}", summary)

        return {
            "summary": summary,
            "results": results_df,
        }

    def evaluate_from_file(self, input_path: str | Path, save_path: str | Path | None = None) -> dict[str, Any]:
        """
        Load an evaluation dataset from disk and run RAGAS on it.
        """
        samples = load_evaluation_samples(input_path)
        return self.evaluate_samples(samples, save_path=save_path)

    def _get_llm_wrapper(self):
        if self._llm_wrapper is None:
            self._llm_wrapper = LangchainLLMWrapper(get_llm())
        return self._llm_wrapper

    def _get_embedding_wrapper(self):
        if self._embedding_wrapper is None:
            self._embedding_wrapper = LangchainEmbeddingsWrapper(get_embedding_model())
        return self._embedding_wrapper

    def _extract_contexts(self, sources: Iterable[Any]) -> list[str]:
        contexts: list[str] = []

        for source in sources or []:
            if isinstance(source, Document):
                contexts.append(source.page_content)
            elif isinstance(source, str):
                contexts.append(source)
            elif isinstance(source, dict):
                contexts.append(str(source.get("page_content", "")))
            else:
                contexts.append(str(getattr(source, "page_content", "")))

        return [context for context in contexts if context]

    def _summarize_results(self, results_df: pd.DataFrame) -> dict[str, float]:
        summary: dict[str, float] = {}

        for metric_name in [
            "faithfulness",
            "context_recall",
            "answer_relevancy",
            "context_precision",
        ]:
            if metric_name in results_df.columns:
                summary[metric_name] = round(float(results_df[metric_name].mean()), 4)

        return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG system with RAGAS.")
    parser.add_argument("--input", required=True, help="Path to JSON or CSV evaluation dataset.")
    parser.add_argument(
        "--output",
        default="data/processed/ragas_evaluation_results.csv",
        help="Path to save the evaluation results CSV.",
    )
    args = parser.parse_args()

    evaluator = RAGEvaluator()
    evaluation_result = evaluator.evaluate_from_file(args.input, save_path=args.output)

    print("RAGAS Evaluation Summary")
    print(json.dumps(evaluation_result["summary"], indent=2))


if __name__ == "__main__":
    main()
