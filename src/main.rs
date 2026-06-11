use rand::RngExt;

const MINVALUE : f32 = 0.0;
const MAXVALUE : f32 = 10.0;
const LR : f32 = 0.01;
const EXIT_THRESHOLD : f32 = 0.01;
const DATASET_SIZE : usize = 100;

struct Model {
    w: f32,
    b: f32
}

impl Model {
    fn new() -> Self {
        let mut rng = rand::rng();

        Self {
            w: rng.random_range(MINVALUE..MAXVALUE),
            b: rng.random_range(MINVALUE..MAXVALUE),
        }
    }

    fn predict(&self, x: f32) -> f32 {
        x * self.w + self.b
    }

    fn train(&mut self, error: f32, x: f32) {
        let grad = 2.0 * error;

        self.w -= LR * grad * x;
        self.b -= LR * grad;
    }
}

struct DataSet {
    data: Vec<(f32, f32)>
}

impl DataSet {
    fn analytic_solution(&self) -> (f32, f32) {
        let n = self.data.len() as f32;

        let mean_x: f32 = self.data.iter().map(|(x, _)| x).sum::<f32>() / n;
        let mean_y: f32 = self.data.iter().map(|(_, y)| y).sum::<f32>() / n;

        let mut num = 0.0;
        let mut den = 0.0;

        for (x, y) in &self.data {
            let dx = x - mean_x;
            let dy = y - mean_y;

            num += dx * dy;
            den += dx * dx;
        }

        let w = num / den;
        let b = mean_y - w * mean_x;

        (w, b)
    }

    fn calc(x: f32, w: f32, b: f32) -> f32 {
        x * w + b
    }

    fn new(w: f32, b: f32, n: f32) -> Self {
        let mut rng = rand::rng();

        let data = (0..DATASET_SIZE)
            .map(|_| {
                let x = rng.random_range(MINVALUE..MAXVALUE);
                let y = Self::calc(x, w, b) + rng.random_range(-n..n);

                (x, y)
            })
            .collect();

        Self {
            data,
        }
    }
}

fn main() {
    let dataset = DataSet::new(3.0, 9.0, 0.01);
    let mut model = Model::new();

    let mut avg_loss = 0.0;
    let alpha = 0.01;

    loop {
        for (x, excepted_y) in &dataset.data {
            let predict_y = model.predict(*x);

            let error = predict_y - excepted_y;
            model.train(error, *x);

            let loss = error * error;
            avg_loss = alpha * loss + (1.0 - alpha) * avg_loss;

            println!("error: {:.8} \t avg_loss: {:.8} \t model(w: {:.8}, b: {:.8})", error, avg_loss, model.w, model.b);
        }

        if avg_loss < EXIT_THRESHOLD {
            break;
        }
    }

    let (w_true, b_true) = dataset.analytic_solution();

    println!("Analytic solution: w = {}, b = {}", w_true, b_true);
    println!("SGD solution: w = {}, b = {}", model.w, model.b);
}