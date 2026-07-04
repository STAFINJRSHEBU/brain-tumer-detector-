$models = @("ResidualCNN", "AttentionCNN", "TransformerEncoder", "VisionTransformer", "HybridFusion")
foreach ($model in $models) {
    Write-Host "============================================================"
    Write-Host " Automatically starting training for $model"
    Write-Host "============================================================"
    py train_model.py --model $model --epochs 25
}
