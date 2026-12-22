CC = gcc
CFLAGS = -O3 -march=native -std=c11 -Wall -Wextra

pcg64-solve: src/solver.c src/lattice.h src/seed.h src/three_words.h
	$(CC) $(CFLAGS) -fopenmp src/solver.c -o $@ -lm

.PHONY: clean
clean:
	rm -f pcg64-solve
