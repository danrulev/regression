seed:
	go run main.go seed
	
prepare:
	go run main.go prepare

predict:
	go run main.go predict

train:
	cd python && python3 train.py

dafault:
	go run main.go

.PHONY: prepare predict