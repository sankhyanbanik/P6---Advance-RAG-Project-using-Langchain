import unittest

from langchain_core.documents import Document

from app.evaluation.evaluation import RAGEvaluator, build_evaluation_dataset


class FakePipeline:
    def run(self, question: str) -> dict:
        return {
            "answer": f"Answer for: {question}",
            "sources": [
                Document(page_content="Context one", metadata={"source": "doc1.txt"}),
                Document(page_content="Context two", metadata={"source": "doc2.txt"}),
            ],
        }


class EvaluationPipelineTests(unittest.TestCase):
    def test_build_evaluation_dataset_has_ragas_columns(self):
        dataset = build_evaluation_dataset([
            {
                "user_input": "What is AI?",
                "response": "AI is machine intelligence.",
                "retrieved_contexts": ["AI is machine intelligence."],
                "reference": "AI is machine intelligence shown by machines.",
            }
        ])

        self.assertEqual(
            dataset.column_names,
            ["user_input", "response", "retrieved_contexts", "reference"]
        )

    def test_prepare_samples_generates_answers_and_contexts(self):
        evaluator = RAGEvaluator(rag_pipeline=FakePipeline())

        rows = evaluator.prepare_samples([
            {
                "question": "What is AI?",
                "ground_truth": "AI is machine intelligence shown by machines.",
            }
        ])

        self.assertEqual(rows[0]["user_input"], "What is AI?")
        self.assertEqual(rows[0]["response"], "Answer for: What is AI?")
        self.assertEqual(rows[0]["retrieved_contexts"], ["Context one", "Context two"])
        self.assertEqual(rows[0]["reference"], "AI is machine intelligence shown by machines.")


if __name__ == "__main__":
    unittest.main()
