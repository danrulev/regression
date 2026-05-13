package service

import (
	"context"
	"regression/internal/models"
	"regression/internal/repository"
)

type IngredientsService struct {
	repo *repository.Repository
}

func NewIngredientsService(repo *repository.Repository) *IngredientsService {
	return &IngredientsService{repo: repo}
}

func (s *IngredientsService) GetIngredients(ctx context.Context) ([]models.Ingredient, error) {
	return s.repo.GetIngredients(ctx)
}
