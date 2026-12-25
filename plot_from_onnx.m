
clc;
clear;
close all;

%% =====================================================
% 1. Load dataset
% ======================================================

data = readtable('bonding_stats_2.csv');

% Remove rows containing missing values
data = rmmissing(data);


%% =====================================================
% 2. Load ONNX model
% ======================================================

net = importNetworkFromONNX('bonding_neural_network.onnx');

% If importNetworkFromONNX is unavailable in your MATLAB
% version, see the note below.


%% =====================================================
% 3. Prediction function
% ======================================================

% Define prediction function
predict_area = @(velocity, particle_temp, substrate_temp) ...
    predict(net, single([velocity(:), ...
                         particle_temp(:), ...
                         substrate_temp(:)]));


%% =====================================================
% 4. Velocity range
% ======================================================

velocity_range = linspace( ...
    min(data.Velocity), ...
    max(data.Velocity), ...
    200);


%% =====================================================
% 5. Temperature levels
% ======================================================

particle_temp_levels = linspace( ...
    min(data.("Particle Temperature")), ...
    max(data.("Particle Temperature")), ...
    4);


substrate_temp_levels = linspace( ...
    min(data.("Substrate Temperature")), ...
    max(data.("Substrate Temperature")), ...
    3);


%% =====================================================
% 6. Area names
% ======================================================

area_names = {
    'Bonded Area'
    'De-bonded Area'
    'Never Bonded Area'
};


%% =====================================================
% 7. Combined plot
% ======================================================

figure('Position', [100 100 1500 1100]);

for row = 1:length(substrate_temp_levels)

    substrate_temp = substrate_temp_levels(row);

    for col = 1:length(area_names)

        subplot(3, 3, (row-1)*3 + col);

        hold on;

        for k = 1:length(particle_temp_levels)

            particle_temp = particle_temp_levels(k);

            % Generate temperature vectors
            particle_temp_vector = ...
                particle_temp * ones(size(velocity_range));

            substrate_temp_vector = ...
                substrate_temp * ones(size(velocity_range));

            % Neural network prediction
            predictions = predict_area( ...
                velocity_range, ...
                particle_temp_vector, ...
                substrate_temp_vector);

            % Plot predicted area
            plot( ...
                velocity_range, ...
                predictions(:, col), ...
                'LineWidth', 2, ...
                'DisplayName', ...
                sprintf('%.1f °C', particle_temp));

        end

        % Plot formatting
        title(sprintf('%s\nSubstrate Temperature = %.1f °C', ...
            area_names{col}, substrate_temp), ...
            'FontSize', 12);

        xlabel('Velocity', 'FontSize', 11);

        ylabel(sprintf('%s (mm^2)', area_names{col}), ...
            'FontSize', 11);

        grid on;
        box on;

        set(gca, ...
            'GridLineStyle', '--', ...
            'GridAlpha', 0.5);

        legend( ...
            'show', ...
            'Location', 'best', ...
            'FontSize', 9, ...
            'Title', ...
            'Particle Temperature');

        hold off;

    end

end


%% =====================================================
% 8. Figure title
% ======================================================

sgtitle({ ...
    'Combined Effect of Particle and Substrate Temperatures', ...
    'on Area vs Velocity'}, ...
    'FontSize', 17, ...
    'FontWeight', 'bold');


%% =====================================================
% 9. Save figure
% ======================================================

exportgraphics( ...
    gcf, ...
    'Combined_Area_vs_Velocity.png', ...
    'Resolution', 300);

disp('Combined plot saved successfully!');

