seed:
	go run ./cmd/main.go seed
	
prepare:
	go run ./cmd/main.go prepare

predict:
	go run ./cmd/main.go predict

train:
	cd python && python3 train.py

dafault:
	go run ./cmd/main.go

.PHONY: prepare predict