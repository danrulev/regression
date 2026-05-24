package handler

import (
	"net/http"
	"regression/internal/models"
	"regression/internal/service"

	"github.com/gin-gonic/gin"
	"go.uber.org/zap"
)

type Handler struct {
	predictService    *service.PredictionModel
	ingredientService *service.IngredientsService

	log *zap.Logger
}

func NewHandler(predictService *service.PredictionModel, ingredientService *service.IngredientsService, log *zap.Logger) *Handler {
	return &Handler{
		predictService:    predictService,
		ingredientService: ingredientService,
		log:               log,
	}
}

func (h *Handler) Init() *gin.Engine {
	gin.SetMode(gin.ReleaseMode)

	router := gin.New()

	router.Use(
		gin.Recovery(),
		h.logging(),
	)

	router.Static("/static", "./static")

	// Или редирект корня на HTML-файл:
	router.GET("/", func(c *gin.Context) {
		c.File("./static/predict.html")
	})
	h.initRoutes(router)

	return router
}

func (h *Handler) initRoutes(router *gin.Engine) {
	api := router.Group("/api")
	{
		api.POST("/predict", h.predict)
		api.GET("/ingredients", h.ingredients)
	}
}

func (h *Handler) predict(c *gin.Context) {
	var req models.PredictRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		h.log.Error("invalid request", zap.Error(err))
		c.JSON(http.StatusBadRequest, gin.H{"error": "invalid request"})
		return
	}

	result, err := h.predictService.Predict(c.Request.Context(), req, true)
	if err != nil {
		h.log.Error("predict error", zap.Error(err))
		c.JSON(http.StatusInternalServerError, gin.H{"error": "predict error"})
		return
	}

	// 🔧 Оборачиваем результат в поле "predictions" для совместимости с фронтендом
	c.JSON(http.StatusOK, gin.H{
		"predictions": result,
		"success":     true,
	})
}

func (h *Handler) ingredients(c *gin.Context) {
	ingredients, err := h.ingredientService.GetIngredients(c.Request.Context())
	if err != nil {
		h.log.Error("get ingredients error", zap.Error(err))
		c.JSON(http.StatusInternalServerError, gin.H{"error": "get ingredients error"})
		return
	}

	c.JSON(http.StatusOK, ingredients)
}
