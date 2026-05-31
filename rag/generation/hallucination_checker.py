# File: rag/generation/hallucination_checker.py

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from core.logger import logger

class HallucinationChecker:
    def __init__(self, threshold: float = 0.65):
        """
        Lightweight Hugging Face NLI model for faithful checking.
        Threshold: Below this confidence score, a response is classified as a hallucination.
        """
        self.model_name = "cross-encoder/nli-deberta-v3-base"
        self.threshold = threshold
        
        logger.info(f"Initializing Hallucination Checker using {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def check_faithfulness(self, context: str, generated_answer: str) -> float:
        """
        Evaluates the entailment score of the generated answer against the context.
        Returns a confidence score between 0.0 (Hallucination) and 1.0 (Faithful).
        """
        if not context.strip() or not generated_answer.strip():
            logger.warning("Empty context or generated answer provided to HallucinationChecker.")
            return 0.0

        inputs = self.tokenizer(
            context,
            generated_answer,
            truncation=True,
            return_tensors="pt",
            max_length=1024,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits

        probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]
        entailment_score = float(probabilities[2])
        contradiction_score = float(probabilities[0])

        logger.info(
            "NLI Evaluation -> Entailment: {entailment:.4f}, Contradiction: {contradiction:.4f}",
            entailment=entailment_score,
            contradiction=contradiction_score,
        )

        if contradiction_score > entailment_score:
            adjusted_score = entailment_score * 0.5
            logger.info(
                "Contradiction exceeds entailment, applying penalty: {adjusted:.4f}",
                adjusted=adjusted_score,
            )
            return adjusted_score

        return entailment_score

    def is_hallucinating(self, context: str, generated_answer: str) -> tuple[bool, float]:
        """Convenience method checking status against target threshold limits."""
        score = self.check_faithfulness(context, generated_answer)
        is_hallucination = score < self.threshold
        logger.info(
            "Hallucination check -> score: {score:.4f}, threshold: {threshold:.4f}, hallucinating: {hallucinating}",
            score=score,
            threshold=self.threshold,
            hallucinating=is_hallucination,
        )
        return is_hallucination, score