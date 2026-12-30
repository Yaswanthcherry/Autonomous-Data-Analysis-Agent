"""
AI/LLM service — findings, features, insights, summary, chat Q&A
"""

import json

from openai import AsyncOpenAI
from app.retrieval.dataset_retriever import build_query_scoped_context
from core.config import settings
from core.error_handling import retry, openai_circuit_breaker
from loguru import logger


class AIService:
    def __init__(self):
        self.client = AsyncOpenAI(
            api_key=settings.GROQ_API_KEY,
            base_url="https://api.groq.com/openai/v1",
        )
        self.model = settings.GROQ_MODEL

    async def explain_findings(
        self, profile: dict, cleaning: dict, anomalies: dict
    ) -> str:
        high_null_cols = [
            c.get("name")
            for c in profile.get("columns", [])
            if c.get("null_pct", 0) > 10
        ]
        top_iqr = dict(list(anomalies.get("iqr", {}).items())[:3])
        prompt = (
            "You are a senior data scientist. "
            "Analyze the following dataset profile and cleaning report.\n"
            "Provide clear, concise findings in plain English (3-5 bullet points).\n\n"
            "Profile summary:\n"
            f"- Rows: {profile.get('rows', 'N/A')}, "
            f"Columns: {profile.get('cols', 'N/A')}\n"
            f"- Duplicate rows: {profile.get('duplicate_rows', 0)}\n"
            f"- Columns with >10% nulls: {high_null_cols}\n\n"
            "Cleaning actions taken:\n"
            f"{json.dumps(cleaning.get('actions', [])[:5], indent=2)}\n\n"
            "IQR outlier summary (top 3 columns):\n"
            f"{json.dumps(top_iqr, indent=2)}\n"
        )

        return await self._complete(prompt)

    async def recommend_features(self, eda: dict, profile: dict) -> str:
        skewed_cols = [c.get("column") for c in eda.get("skewed_columns", [])]
        high_card_cols = [
            c.get("column") for c in eda.get("high_cardinality_columns", [])
        ]
        prompt = (
            "You are a machine learning expert. Based on the EDA below, recommend:\n"
            "1. Which features are most promising for modeling\n"
            "2. Which features to drop or transform\n"
            "3. Any feature engineering ideas\n\n"
            f"Task type: {eda.get('task_type')}\n"
            f"Target column: {eda.get('target_candidate')}\n"
            f"Skewed columns: {skewed_cols}\n"
            f"High cardinality columns: {high_card_cols}\n"
            "Top correlations with target available in correlation matrix.\n\n"
            "Be specific and actionable. Use bullet points.\n"
        )

        return await self._complete(prompt)

    async def generate_business_insights(
        self, eda: dict, model_results: list[dict]
    ) -> str:

        best = next(
            (m for m in model_results if m.get("is_best")),
            model_results[0] if model_results else {},
        )

        top_features = (
            list(best.get("feature_importance", {}).keys())[:5] if best else []
        )

        prompt = (
            "You are a business intelligence analyst. "
            "Generate 5-7 actionable business insights based on:\n\n"
            f"Task type: {eda.get('task_type')}\n"
            f"Target variable: {eda.get('target_candidate')}\n"
            f"Best model: {best.get('model_name', 'N/A')}\n"
            f"Model metrics: {best.get('metrics', {})}\n"
            f"Most important features: {top_features}\n"
            f"Class distribution: {eda.get('class_balance', {})}\n\n"
            "Write insights a business stakeholder can act on.\n"
            "No technical jargon.\n"
            "Use numbered list.\n"
        )

        return await self._complete(prompt)

    async def generate_executive_summary(
        self,
        profile: dict,
        eda: dict,
        model_results: list[dict],
        findings: str,
        insights: str,
    ) -> str:

        best = next((m for m in model_results if m.get("is_best")), {})

        prompt = f"""Write a concise executive summary (200-300 words) for a data analysis report.

Dataset: {profile.get('rows', 'N/A')} rows, {profile.get('cols', 'N/A')} columns

Analysis type: {eda.get('task_type', 'exploratory')}

Target variable: {eda.get('target_candidate', 'N/A')}

Best performing model: {best.get('model_name', 'N/A')}

Model performance: {best.get('metrics', {})}

Key findings:
{findings[:500]}

Business insights:
{insights[:500]}

The summary should cover:
- what was analyzed
- key patterns found
- model performance
- top recommendations
"""

        return await self._complete(prompt)

    async def answer_question(
        self, question: str, context: dict, history: list[dict]
    ) -> str:

        system = """You are an expert AI Data Analyst assistant.
Answer questions about the dataset analysis concisely and accurately.
Use data from the context provided.
If something isn't in the context, say so rather than guessing.
"""

        messages = [{"role": "system", "content": system}]

        scoped_payload: dict = {
            "profile": (
                context.get("results", [{}])[0].get("data", {})
                if context.get("results")
                else {}
            ),
            "task_type": next(
                (
                    r["data"].get("task_type")
                    for r in context.get("results", [])
                    if r.get("type") == "eda"
                ),
                None,
            ),
            "best_model": next(
                (m for m in context.get("models", []) if m.get("is_best")), {}
            ),
            "executive_summary": (context.get("summary") or "")[:600] or None,
        }

        if isinstance(context.get("active_dataset"), dict):
            scoped_payload["active_dataset"] = build_query_scoped_context(
                question,
                context["active_dataset"],
                context.get("relevant_turns") or history,
                top_k_cols=10,
                top_k_turns=4,
                doc_chunks=context.get("doc_chunks"),
            )

        context_str = json.dumps(scoped_payload, indent=2)
        if len(context_str) > 3800 and "results" in context:
            # Trim generic result blob before ever dropping retrieved active_dataset schema
            scoped_payload["profile"] = {}
            context_str = json.dumps(scoped_payload, indent=2)[:3800]

        messages.append(
            {"role": "user", "content": f"Context from analysis:\n{context_str}"}
        )

        for msg in history[-6:]:
            messages.append({"role": msg["role"], "content": msg["content"]})

        messages.append({"role": "user", "content": question})

        return await self._complete_messages(messages)

    async def _complete(self, prompt: str) -> str:
        return await self._complete_messages([{"role": "user", "content": prompt}])

    @retry(max_attempts=3, delay=1.0, backoff=2.0, exceptions=(Exception,))
    @openai_circuit_breaker.call
    async def _complete_messages(self, messages: list[dict]) -> str:

        try:
            resp = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=1000,
                temperature=0.4,
            )

            return resp.choices[0].message.content.strip()

        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            raise
