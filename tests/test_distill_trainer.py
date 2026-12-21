import pytest
import torch
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Seq2SeqTrainingArguments,
    TrainerCallback,
)

from angelslim.compressor.distill.trainer import DistillSeq2SeqTrainer

CFG = LlamaConfig(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    max_position_embeddings=64,
)


class _GradCapture(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        self.grad = torch.cat(
            [p.grad.detach().flatten().clone() for p in model.parameters() if p.grad is not None]
        )


def _first_step_grad(tmp_path, student_state, teacher, data, batch_size, grad_accum):
    student = LlamaForCausalLM(CFG)
    student.load_state_dict(student_state)
    capture = _GradCapture()
    args = Seq2SeqTrainingArguments(
        output_dir=str(tmp_path / f"bs{batch_size}_ga{grad_accum}"),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        max_steps=1,
        max_grad_norm=1e9,
        report_to=[],
        use_cpu=True,
        save_strategy="no",
        logging_strategy="no",
        disable_tqdm=True,
    )
    trainer = DistillSeq2SeqTrainer(
        model=student,
        teacher_model=teacher,
        args=args,
        train_dataset=data,
        loss_config={"loss_type": "kl", "lm_loss_weight": 1.0, "kd_loss_weight": 1.0},
        callbacks=[capture],
    )
    result = trainer.train()
    return capture.grad, result.training_loss


@pytest.mark.parametrize("grad_accum", [2, 4])
def test_distill_gradient_accumulation_matches_full_batch(tmp_path, grad_accum):
    torch.manual_seed(0)
    student_state = LlamaForCausalLM(CFG).state_dict()
    teacher = LlamaForCausalLM(CFG)
    ids = torch.randint(0, CFG.vocab_size, (4, 16))
    data = [
        {"input_ids": row, "labels": row.clone(), "attention_mask": torch.ones_like(row)}
        for row in ids
    ]

    full_grad, full_loss = _first_step_grad(tmp_path, student_state, teacher, data, 4, 1)
    accum_grad, accum_loss = _first_step_grad(
        tmp_path, student_state, teacher, data, 4 // grad_accum, grad_accum
    )

    torch.testing.assert_close(accum_grad, full_grad, rtol=1e-4, atol=1e-6)
    assert accum_loss == pytest.approx(full_loss, rel=1e-4)
