
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


class LocalLLM:

    def __init__(self):

        self.device = "cpu"
        torch.set_num_threads(4)

        print("Loading tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME
        )

        print("Loading local language model...")

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype="auto",
            low_cpu_mem_usage=True
        )

        self.model.to(self.device)
        self.model.eval()

        print("LLM loaded successfully!")

    def generate(self, question, context=""):

        messages = [
            {
                "role": "system",
                "content": """
You are a precise document question-answering assistant.

STRICT RULES:

1. Answer only using the supplied document context.
2. Never invent or assume information.
3. Preserve names, dates, amounts and IDs exactly.
4. Match table values with their correct rows and columns.
5. Never change or calculate document values.
6. If information is missing, say:
   This information is not available in the document.
7. If information is unclear, say:
   The information is unclear in the document.
8. Give direct and concise answers.
9. Accuracy is more important than completeness.
"""
            },
            {
                "role": "user",
                "content": f"""
DOCUMENT CONTEXT:
-----------------
{context}
-----------------

QUESTION:
{question}

Answer using only the supplied context.
"""
            }
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        )

        with torch.inference_mode():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated_tokens = outputs[0][
            inputs["input_ids"].shape[1]:
        ]

        answer = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        )

        return answer.strip()


if __name__ == "__main__":

    llm = LocalLLM()

    question = "What is machine learning?"

    answer = llm.generate(question)

    print("\nQuestion:", question)
    print("\nAI Answer:", answer)
