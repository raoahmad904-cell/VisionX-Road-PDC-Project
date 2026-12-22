#define _POSIX_C_SOURCE 200809L

#include "index_pipeline.h"

#include <errno.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdlib.h>

enum { QUEUE_SIZE = 32 };

typedef struct {
    char *path;
    float features[FEATURE_DIM];
    int status;
} Job;

typedef struct {
    Job *queue[QUEUE_SIZE];
    size_t read_position;
    size_t write_position;
    pthread_mutex_t mutex;
    sem_t slots;
    sem_t pending;
    sem_t completed;
} Queue;

typedef struct {
    pthread_t thread;
    Queue *queue;
    FeatureEncoder *encoder;
} Worker;

static void wait_for(sem_t *semaphore)
{
    while (sem_wait(semaphore) < 0 && errno == EINTR) {
    }
}

static int init_queue(Queue *queue)
{
    if (pthread_mutex_init(&queue->mutex, NULL)) {
        return -1;
    }
    if (sem_init(&queue->slots, 0, QUEUE_SIZE) == 0) {
        if (sem_init(&queue->pending, 0, 0) == 0) {
            if (sem_init(&queue->completed, 0, 0) == 0) {
                return 0;
            }
            sem_destroy(&queue->pending);
        }
        sem_destroy(&queue->slots);
    }
    pthread_mutex_destroy(&queue->mutex);
    return -1;
}

static void enqueue(Queue *queue, Job *job)
{
    wait_for(&queue->slots);
    pthread_mutex_lock(&queue->mutex);
    queue->queue[queue->write_position] = job;
    queue->write_position = (queue->write_position + 1) % QUEUE_SIZE;
    pthread_mutex_unlock(&queue->mutex);
    sem_post(&queue->pending);
}

static Job *dequeue(Queue *queue)
{
    wait_for(&queue->pending);
    pthread_mutex_lock(&queue->mutex);
    Job *job = queue->queue[queue->read_position];
    queue->read_position = (queue->read_position + 1) % QUEUE_SIZE;
    pthread_mutex_unlock(&queue->mutex);
    sem_post(&queue->slots);
    return job;
}

static void *encode_worker(void *argument)
{
    Worker *worker = argument;
    for (Job *job = dequeue(worker->queue); job; job = dequeue(worker->queue)) {
        job->status = feature_encode(worker->encoder, job->path, job->features);
        sem_post(&worker->queue->completed);
    }
    return NULL;
}

static int encode_batch(Queue *queue, const char *dataset, const json_t *rows, size_t offset,
                        Job *jobs, FILE *metadata, FILE *embeddings)
{
    const size_t remaining = json_array_size(rows) - offset;
    const size_t count = remaining < QUEUE_SIZE ? remaining : QUEUE_SIZE;
    size_t submitted = 0;
    int ok = 1;
    for (; submitted < count; ++submitted) {
        json_t *row = json_array_get(rows, offset + submitted);
        jobs[submitted].path = index_path(dataset, json_string_value(json_object_get(row, "relative_path")));
        if (!jobs[submitted].path) {
            ok = 0;
            break;
        }
        enqueue(queue, &jobs[submitted]);
    }
    for (size_t i = 0; i < submitted; ++i) {
        wait_for(&queue->completed);
    }
    for (size_t i = 0; i < submitted; ++i) {
        json_t *row = json_array_get(rows, offset + i);
        const char *relative = json_string_value(json_object_get(row, "relative_path"));
        const int mask = (int)json_integer_value(json_object_get(row, "label_mask"));
        ok = ok && jobs[i].status == 0 &&
             fwrite(jobs[i].features, sizeof(float), FEATURE_DIM, embeddings) == FEATURE_DIM &&
             fprintf(metadata, "%zu,%s,%d\n", offset + i, relative, mask) > 0;
        free(jobs[i].path);
    }
    return ok ? 0 : -1;
}

int index_encode_rows(const char *dataset, const char *model, FeatureEncoder *encoder, const json_t *rows,
                      size_t offset, int workers, FILE *metadata, FILE *embeddings)
{
    Queue queue = {0};
    Worker pool[MAX_INDEX_WORKERS] = {0};
    Job *jobs = calloc(QUEUE_SIZE, sizeof(*jobs));
    if (!jobs || workers < 1 || workers > MAX_INDEX_WORKERS || init_queue(&queue) < 0) {
        free(jobs);
        return -1;
    }
    int running = 0;
    for (; running < workers; ++running) {
        Worker *worker = &pool[running];
        worker->queue = &queue;
        worker->encoder = running ? feature_open(model) : encoder;
        if (!worker->encoder || feature_fingerprint(worker->encoder) != feature_fingerprint(encoder) ||
            pthread_create(&worker->thread, NULL, encode_worker, worker) != 0) {
            if (running) {
                feature_close(worker->encoder);
            }
            break;
        }
    }

    int ok = running == workers;
    const size_t count = json_array_size(rows);
    for (size_t i = offset; ok && i < count; i += QUEUE_SIZE) {
        ok = encode_batch(&queue, dataset, rows, i, jobs, metadata, embeddings) == 0;
        const size_t written = i + QUEUE_SIZE < count ? i + QUEUE_SIZE : count;
        if (ok && ((i - offset) % (QUEUE_SIZE * 8) == 0 || written == count)) {
            fprintf(stderr, "progress %zu %zu\n", written, count);
        }
    }
    for (int i = 0; i < running; ++i) {
        enqueue(&queue, NULL);
    }
    for (int i = 0; i < running; ++i) {
        pthread_join(pool[i].thread, NULL);
        if (i) {
            feature_close(pool[i].encoder);
        }
    }
    sem_destroy(&queue.completed);
    sem_destroy(&queue.pending);
    sem_destroy(&queue.slots);
    pthread_mutex_destroy(&queue.mutex);
    free(jobs);
    if (running != workers) {
        fputs("Could not start all index workers.\n", stderr);
    }
    return ok ? 0 : -1;
}
