import torch
from torch.nn.utils.rnn import pad_sequence

from .mlm_masking import mask_tokens


class MLMCollator:

    def __init__(
        self,
        pad_token_id: int,
        mask_token_id: int,
        vocab_size: int,
        mlm_prob: float = 0.15,
        generator: torch.Generator | None = None,
    ):
        self.pad_token_id = pad_token_id
        self.mask_token_id = mask_token_id
        self.vocab_size = vocab_size
        self.mlm_prob = mlm_prob
        self.generator = generator

    def _pad_sequences(self, examples):

        input_ids = pad_sequence(
            [example["input_ids"] for example in examples],
            batch_first=True,
            padding_value=self.pad_token_id,
        )

        token_type_ids = pad_sequence(
            [example["token_type_ids"] for example in examples],
            batch_first=True,
            padding_value=0,
        )

        special_tokens_mask = pad_sequence(
            [example["special_tokens_mask"] for example in examples],
            batch_first=True,
            padding_value=1,
        )

        return input_ids, token_type_ids, special_tokens_mask

    def _create_attention_mask(self, input_ids):
        return (input_ids != self.pad_token_id).long()

    def _apply_mlm_masking(self, input_ids, special_tokens_mask):
        masked_input_ids, labels = mask_tokens(
            input_ids=input_ids,
            special_tokens_mask=special_tokens_mask,
            vocab_size=self.vocab_size,
            mask_token_id=self.mask_token_id,
            mlm_prob=self.mlm_prob,
            generator=self.generator,
        )

        return masked_input_ids, labels

    def __call__(self, examples):
        input_ids, token_type_ids, special_tokens_mask = self._pad_sequences(examples)

        attention_mask = self._create_attention_mask(input_ids)

        masked_input_ids, labels = self._apply_mlm_masking(
            input_ids,
            special_tokens_mask,
        )

        return {
            "input_ids": masked_input_ids,
            "token_type_ids": token_type_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
