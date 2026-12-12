import os
import sys


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

TOKENIZER_DIR = os.path.join(
    PROJECT_ROOT,
    "tokenizer"
)

sys.path.insert(
    0,
    TOKENIZER_DIR
)

from tokenizer import ZyrnexaTokenizer


def main():

    print("Building ZYRNEXA tokenizer...")
    print()

    texts = [
        """
        Zyrnexa is a language model built from scratch.
        Zyrnexa learns by predicting the next token.
        Python is a programming language.
        Software is built from code.
        Code can solve problems.
        Machine learning uses data to train models.
        Artificial intelligence can process information.
        """
    ]

    tokenizer = ZyrnexaTokenizer(
        vocab_size=8000
    )

    tokenizer.train(texts)

    tokenizer_path = os.path.join(
        TOKENIZER_DIR,
        "tokenizer.json"
    )

    tokenizer.save(
        tokenizer_path
    )

    print("Tokenizer vocabulary:")
    print(
        len(tokenizer.token_to_id)
    )

    print()

    print("Tokenizer saved:")
    print(tokenizer_path)


if __name__ == "__main__":
    main()